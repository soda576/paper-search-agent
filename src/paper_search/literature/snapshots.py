import asyncio
import hashlib
import json
import tempfile
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSource,
    LiteratureSourceError,
    SourcePaper,
)
from paper_search.orchestration.budget import ApiCallLedger, BudgetExhausted
from paper_search.orchestration.models import SearchExecution
from paper_search.planning.models import ParsedSearchIntent

SnapshotMode = Literal["record", "replay"]


class SnapshotQuery(BaseModel):
    query: str
    year_from: int | None
    year_to: int | None
    published_before: date | None
    publication_types: tuple[str, ...]
    authors: tuple[str, ...]
    venues: tuple[str, ...]
    limit: int
    title_match: bool


class SnapshotPaper(BaseModel):
    provider: str
    provider_work_id: str
    title: str
    authors: tuple[str, ...]
    year: int | None
    venue: str | None
    abstract: str | None
    doi: str | None
    source_url: str
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    landing_url: str | None = None
    license: str | None = None
    citation_count: int | None = None


class SourceResponseSnapshot(BaseModel):
    schema_version: Literal[1] = 1
    provider: str
    query_key: str
    query: SnapshotQuery
    status: Literal["completed", "failed", "timeout"]
    papers: tuple[SnapshotPaper, ...] = ()
    api_calls: int = Field(default=0, ge=0)
    error_code: str | None = None
    recorded_at: datetime


class CandidatePoolSnapshot(BaseModel):
    schema_version: Literal[1] = 1
    case_id: str
    retrieval_mode: str
    query: str
    query_date: date | None
    intent: ParsedSearchIntent
    execution: SearchExecution
    recorded_at: datetime


class SourceSnapshotStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def key_for(self, provider: str, query: LiteratureQuery) -> str:
        payload = {
            "schema_version": 1,
            "provider": provider,
            "query": self._query_payload(query),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def load(
        self,
        provider: str,
        query: LiteratureQuery,
    ) -> SourceResponseSnapshot | None:
        path = self._path(provider, self.key_for(provider, query))
        if not path.exists():
            return None
        return SourceResponseSnapshot.model_validate_json(path.read_text())

    def save(self, snapshot: SourceResponseSnapshot) -> Path:
        path = self._path(snapshot.provider, snapshot.query_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = snapshot.model_dump_json(indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary.write("\n")
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)
        return path

    def create(
        self,
        provider: str,
        query: LiteratureQuery,
        *,
        status: Literal["completed", "failed", "timeout"],
        papers: list[SourcePaper] | None = None,
        api_calls: int = 0,
        error_code: str | None = None,
    ) -> SourceResponseSnapshot:
        return SourceResponseSnapshot(
            provider=provider,
            query_key=self.key_for(provider, query),
            query=SnapshotQuery.model_validate(self._query_payload(query)),
            status=status,
            papers=tuple(
                SnapshotPaper.model_validate(asdict(paper))
                for paper in (papers or [])
            ),
            api_calls=api_calls,
            error_code=error_code,
            recorded_at=datetime.now(UTC),
        )

    def _path(self, provider: str, query_key: str) -> Path:
        return self.root / "source-responses-v1" / provider / f"{query_key}.json"

    @staticmethod
    def _query_payload(query: LiteratureQuery) -> dict[str, object]:
        return {
            "query": query.query,
            "year_from": query.year_from,
            "year_to": query.year_to,
            "published_before": (
                query.published_before.isoformat()
                if query.published_before is not None
                else None
            ),
            "publication_types": query.publication_types,
            "authors": query.authors,
            "venues": query.venues,
            "limit": query.limit,
            "title_match": query.title_match,
        }


class CandidatePoolSnapshotStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def load(
        self,
        case_id: str,
        retrieval_mode: str,
        *,
        query: str,
        query_date: date | None,
    ) -> CandidatePoolSnapshot | None:
        path = self._path(case_id, retrieval_mode)
        if not path.exists():
            return None
        snapshot = CandidatePoolSnapshot.model_validate_json(path.read_text())
        if snapshot.query != query or snapshot.query_date != query_date:
            raise ValueError(
                f"candidate snapshot metadata mismatch for {case_id}"
            )
        return snapshot

    def save(
        self,
        *,
        case_id: str,
        retrieval_mode: str,
        query: str,
        query_date: date | None,
        intent: ParsedSearchIntent,
        execution: SearchExecution,
    ) -> Path:
        snapshot = CandidatePoolSnapshot(
            case_id=case_id,
            retrieval_mode=retrieval_mode,
            query=query,
            query_date=query_date,
            intent=intent,
            execution=execution,
            recorded_at=datetime.now(UTC),
        )
        path = self._path(case_id, retrieval_mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = snapshot.model_dump_json(indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary.write("\n")
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)
        return path

    def archive_failed_attempt(self, case_id: str, retrieval_mode: str) -> Path:
        path = self._path(case_id, retrieval_mode)
        if not path.exists():
            raise ValueError("candidate snapshot to archive does not exist")
        index = 1
        while self._failed_attempt_path(case_id, retrieval_mode, index).exists():
            index += 1
        archived = self._failed_attempt_path(case_id, retrieval_mode, index)
        path.replace(archived)
        return archived

    def failed_attempt_count(self, case_id: str, retrieval_mode: str) -> int:
        index = 1
        while self._failed_attempt_path(case_id, retrieval_mode, index).exists():
            index += 1
        return index - 1

    def _path(self, case_id: str, retrieval_mode: str) -> Path:
        safe_case_id = hashlib.sha256(case_id.encode()).hexdigest()[:16]
        return (
            self.root
            / "candidate-pools-v1"
            / safe_case_id
            / f"{retrieval_mode}.json"
        )

    def _failed_attempt_path(
        self,
        case_id: str,
        retrieval_mode: str,
        index: int,
    ) -> Path:
        return self._path(case_id, f"{retrieval_mode}.failed-attempt-{index}")


class SnapshottingLiteratureSource:
    def __init__(
        self,
        source: LiteratureSource,
        store: SourceSnapshotStore,
        *,
        mode: SnapshotMode,
        replay_failures: bool = True,
    ) -> None:
        self.source = source
        self.store = store
        self.mode = mode
        self.replay_failures = replay_failures
        self.name = source.name

    async def search(
        self,
        query: LiteratureQuery,
        *,
        ledger: ApiCallLedger | None = None,
    ) -> list[SourcePaper]:
        existing = self.store.load(self.name, query)
        if existing is not None and (
            existing.status == "completed"
            or self.replay_failures
            or self.mode == "replay"
        ):
            await self._reserve_recorded_calls(existing, ledger)
            return self._restore(existing)
        if self.mode == "replay":
            raise LiteratureSourceError(
                "SNAPSHOT_MISS",
                f"no {self.name} snapshot for query {query.query!r}",
            )

        used_before = ledger.used if ledger is not None else 0
        try:
            papers = await self.source.search(query, ledger=ledger)
        except asyncio.CancelledError:
            self._save_failure(
                query,
                status="timeout",
                error_code="PROVIDER_TIMEOUT",
                api_calls=self._api_call_delta(ledger, used_before),
            )
            raise
        except LiteratureSourceError as error:
            self._save_failure(
                query,
                status="failed",
                error_code=error.code,
                api_calls=self._api_call_delta(ledger, used_before),
            )
            raise
        except Exception:
            self._save_failure(
                query,
                status="failed",
                error_code="PROVIDER_UNAVAILABLE",
                api_calls=self._api_call_delta(ledger, used_before),
            )
            raise

        self.store.save(
            self.store.create(
                self.name,
                query,
                status="completed",
                papers=papers,
                api_calls=self._api_call_delta(ledger, used_before),
            )
        )
        return papers

    def _save_failure(
        self,
        query: LiteratureQuery,
        *,
        status: Literal["failed", "timeout"],
        error_code: str,
        api_calls: int,
    ) -> None:
        self.store.save(
            self.store.create(
                self.name,
                query,
                status=status,
                api_calls=api_calls,
                error_code=error_code,
            )
        )

    @staticmethod
    def _api_call_delta(
        ledger: ApiCallLedger | None,
        used_before: int,
    ) -> int:
        return 0 if ledger is None else ledger.used - used_before

    @staticmethod
    async def _reserve_recorded_calls(
        snapshot: SourceResponseSnapshot,
        ledger: ApiCallLedger | None,
    ) -> None:
        if ledger is None:
            return
        try:
            for _ in range(snapshot.api_calls):
                await ledger.reserve()
        except BudgetExhausted as error:
            raise LiteratureSourceError(
                "API_BUDGET_EXHAUSTED",
                "snapshot replay exceeded the academic API budget",
            ) from error

    @staticmethod
    def _restore(snapshot: SourceResponseSnapshot) -> list[SourcePaper]:
        if snapshot.status != "completed":
            raise LiteratureSourceError(
                snapshot.error_code or "SNAPSHOT_SOURCE_FAILED",
                f"recorded {snapshot.provider} response status is {snapshot.status}",
            )
        return [
            SourcePaper(**paper.model_dump())
            for paper in snapshot.papers
        ]
