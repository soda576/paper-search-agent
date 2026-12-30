"""One-hop online citation lookup. Each instance belongs to one desktop search."""

import asyncio
import re
import time
from contextlib import nullcontext
from urllib.parse import quote
from uuid import UUID

import httpx

from paper_search.citations.models import CitationExpansionStats, PaperRelation, RelationType
from paper_search.literature.candidate_pool import (
    CandidatePool,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_title,
)
from paper_search.literature.identity import is_published_after_cutoff
from paper_search.literature.providers.openalex import _WORK_FIELDS, OpenAlexSource
from paper_search.literature.providers.semantic_scholar import _FIELDS, SemanticScholarSource
from paper_search.literature.sources import SourcePaper
from paper_search.models import PaperCandidate
from paper_search.orchestration.models import SearchExecution
from paper_search.planning.query_generator import citation_seed_query


def citation_request(text: str) -> tuple[str, RelationType] | None:
    text = text.strip().rstrip("。?？")
    cited = citation_seed_query(text)
    if cited:
        return cited.strip('《》“”" '), RelationType.CITED_BY
    match = re.fullmatch(r"(?:show |find )?references of (.+)", text, re.I) or re.fullmatch(
        r"(?:查找|列出|查看)?《(.+?)》的?参考文献", text
    )
    if match:
        return match[1].strip('《》“”" '), RelationType.REFERENCES
    return None


def identifier(seed: PaperCandidate) -> str | None:
    for prov in seed.provenance:
        if prov.provider == "semantic_scholar" and prov.provider_work_id:
            return prov.provider_work_id
    if seed.arxiv_id:
        return f"ARXIV:{normalize_arxiv_id(seed.arxiv_id)}"
    if seed.doi:
        return f"DOI:{normalize_doi(seed.doi)}"
    return None


def matches(seed: PaperCandidate, record: dict) -> bool:
    ids = record.get("externalIds") or {}
    if not isinstance(ids, dict) or not isinstance(record.get("title"), str):
        return False
    if normalize_title(record["title"]) != normalize_title(seed.title):
        return False
    if (
        seed.year
        and record.get("year")
        and (not isinstance(record["year"], int) or abs(seed.year - record["year"]) > 1)
    ):
        return False
    authors = record.get("authors") or []
    if authors and (not isinstance(authors, list) or not isinstance(authors[0], dict)):
        return False
    if seed.authors and authors and authors[0].get("name"):
        if normalize_title(seed.authors[0]).split()[-1:] != normalize_title(authors[0]["name"]).split()[-1:]:
            return False
    return (
        identifier(seed) in {record.get("paperId"), f"CorpusID:{record.get('corpusId')}"}
        or bool(seed.doi and normalize_doi(seed.doi) == normalize_doi(ids.get("DOI")))
        or bool(seed.arxiv_id and normalize_arxiv_id(seed.arxiv_id) == normalize_arxiv_id(ids.get("ArXiv")))
    )


class DesktopCitations:
    def __init__(self, sources, direction: RelationType):
        self.s2 = next((s for s in sources if isinstance(s, SemanticScholarSource)), None)
        self.oa = next((s for s in sources if isinstance(s, OpenAlexSource)), None)
        self.direction = direction
        self.results: dict[UUID, list[SourcePaper]] = {}
        self.requests: list[dict] = []
        self.selected: list[dict] = []
        self.started = time.monotonic()

    async def _request(self, source, seeds, params, *, body=None, path="", timeout):
        s2 = source is self.s2
        start = time.monotonic()
        sent = None
        trace = {
            "start_ms": round(1000 * (start - self.started)),
            "provider": source.name,
            "seeds": [str(s.id) for s in seeds],
            "status": "timeout",
        }
        self.requests.append(trace)
        try:
            async with asyncio.timeout(timeout):
                headers = {}
                if s2:
                    await source.rate_gate.wait()
                    url = source.settings.semantic_scholar_url.removesuffix("/search") + path
                    if source.settings.semantic_scholar_api_key:
                        headers["x-api-key"] = source.settings.semantic_scholar_api_key
                else:
                    if source.rate_limited:
                        trace["status"] = "429"
                        return None
                    url = source.settings.openalex_url
                    if source.settings.openalex_api_key:
                        params["api_key"] = source.settings.openalex_api_key
                sent = time.monotonic()
                shared = source.client and source.transport is None
                async with (
                    nullcontext(source.client)
                    if shared
                    else httpx.AsyncClient(transport=source.transport, trust_env=False) as client
                ):
                    response = await client.request(
                        "POST" if body else "GET", url, params=params, json=body, headers=headers
                    )
                trace["status"] = str(response.status_code)
                if response.status_code == 429 and not s2:
                    source.defer(response.headers.get("Retry-After", ""))
                if response.status_code == 429 and s2:
                    retry = response.headers.get("Retry-After", "")
                    if retry.isdigit():
                        source.rate_gate.defer(int(retry))
                if response.is_success:
                    return response.json()
        except asyncio.CancelledError:
            trace["status"] = "cancelled"
            raise
        except (TimeoutError, httpx.TimeoutException):
            pass
        except (httpx.RequestError, ValueError):
            trace["status"] = "error"
        finally:
            end = time.monotonic()
            trace.update(
                queue_ms=round(1000 * ((sent or end) - start)),
                sent=sent is not None,
                network_ms=round(1000 * (end - (sent or end))),
            )

    async def _openalex(self, seed, timeout):
        key = "cites" if self.direction == RelationType.CITED_BY else "cited_by"
        params = {
            "filter": f"{key}:{normalize_openalex_id(seed.openalex_id)}",
            "per-page": 40 if self.direction == RelationType.CITED_BY else 100,
            "select": _WORK_FIELDS.replace("locations,", ""),
        }
        data = await self._request(self.oa, [seed], params, timeout=timeout)
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            rows = data["results"]
            papers = [self.oa._normalize(row) for row in rows if isinstance(row, dict) and row.get("title")]
            if papers or not rows:
                self.results.setdefault(seed.id, papers)

    async def _reference_batch(self, eligible, end):
        fields = "paperId,corpusId,externalIds,title,year,authors," + ",".join(
            f"references.{field}" for field in _FIELDS.split(",")
        )
        ids = [identifier(s) for s in eligible]
        for attempt in range(2):
            records = await self._request(
                self.s2,
                eligible,
                {"fields": fields},
                path="/batch",
                body={"ids": ids},
                timeout=min(3.15, end - time.monotonic()),
            )
            for record in records if isinstance(records, list) else []:
                if not isinstance(record, dict) or not isinstance(record.get("references"), list):
                    continue
                bound = [s for s in eligible if matches(s, record)]
                if len(bound) != 1:
                    continue
                rows = record["references"]
                papers = [p for r in rows if isinstance(r, dict) and (p := self.s2._normalize(r))]
                if papers or not rows:
                    self.results.setdefault(bound[0].id, papers[:100])
            if attempt or not isinstance(records, list) or time.monotonic() >= end:
                break
            # Only retry an unbound seed if no independent OpenAlex path exists.
            retry = []
            for seed in eligible:
                if seed.id in self.results or (self.oa and seed.openalex_id):
                    continue
                aliases = [
                    f"ARXIV:{normalize_arxiv_id(seed.arxiv_id)}" if seed.arxiv_id else None,
                    f"DOI:{normalize_doi(seed.doi)}" if seed.doi else None,
                ]
                alternate = next((a for a in aliases if a and a != identifier(seed)), None)
                if alternate:
                    retry.append((seed, alternate))
            if not retry:
                break
            eligible, ids = zip(*retry, strict=True)

    async def fetch(self, seeds, timeout=4.5):
        end = time.monotonic() + timeout
        eligible = [s for s in seeds if identifier(s)]
        if self.direction == RelationType.REFERENCES and self.s2 and eligible and timeout > 0:
            # Leave part of the same deadline for the independent reference index.
            async with asyncio.TaskGroup() as group:
                primary = group.create_task(self._reference_batch(eligible, end))
                await asyncio.wait([primary], timeout=min(1.2, timeout * 0.3))
                pending = {primary}
                if self.oa:
                    for seed in seeds:
                        if seed.openalex_id and seed.id not in self.results and time.monotonic() < end:
                            pending.add(group.create_task(self._openalex(seed, end - time.monotonic())))
                while pending and any(s.id not in self.results for s in seeds):
                    _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
            return
        if self.oa:
            async with asyncio.TaskGroup() as group:
                for seed in seeds:
                    if seed.id not in self.results and seed.openalex_id and time.monotonic() < end:
                        budget = end - time.monotonic()
                        if self.direction == RelationType.CITED_BY and self.s2 and identifier(seed):
                            budget = min(2.6, budget)
                        group.create_task(self._openalex(seed, budget))
        if self.direction == RelationType.CITED_BY and self.s2:
            for seed in eligible:
                if seed.id not in self.results and time.monotonic() < end:
                    data = await self._request(
                        self.s2,
                        [seed],
                        {"fields": _FIELDS, "limit": 40},
                        path=f"/{quote(identifier(seed), safe='')}/citations",
                        timeout=end - time.monotonic(),
                    )
                    if isinstance(data, dict) and isinstance(data.get("data"), list):
                        papers = [
                            p
                            for row in data["data"]
                            if isinstance(row, dict)
                            and isinstance(row.get("citingPaper"), dict)
                            and (p := self.s2._normalize(row["citingPaper"]))
                        ]
                        if papers or not data["data"]:
                            self.results.setdefault(seed.id, papers)

    def merge(self, execution: SearchExecution, seeds, intent, *, explicit=False):
        pool = CandidatePool(list(execution.candidates))
        original = {p.id for p in execution.candidates}
        edges = {}
        ids = tuple(s.id for s in seeds)
        for seed in seeds:
            for rank, paper in enumerate(self.results.get(seed.id, []), 1):
                if is_published_after_cutoff(paper.year, intent.published_before):
                    continue
                if explicit and (intent.year_from or intent.year_to):
                    if not paper.year or not (intent.year_from or 0) <= paper.year <= (
                        intent.year_to or 9999
                    ):
                        continue
                if normalize_title(seed.title) == normalize_title(paper.title):
                    continue
                candidate = pool.add(paper, query_id=f"citation:{seed.id}", rank=rank)
                if candidate.id != seed.id:
                    edges[seed.id, candidate.id] = PaperRelation(
                        seed_id=seed.id,
                        related_id=candidate.id,
                        relation_type=self.direction,
                        provider=paper.provider,
                    )
        related = {edge.related_id for edge in edges.values()}
        added = tuple(p.id for p in pool.items() if p.id in related and p.id not in original)
        missing = [key for key in ids if key not in self.results]
        stats = CitationExpansionStats(
            relation_type=self.direction,
            seed_count=len(ids),
            seed_ids=ids,
            successful_seed_count=len(ids) - len(missing),
            requested_per_seed=40 if self.direction == RelationType.CITED_BY else 100,
            returned_count=len(edges),
            added_unique_count=len(added),
            marginal_yield=len(added) / max(1, len(edges)),
        )
        return execution.model_copy(
            update={
                "api_calls": execution.api_calls + sum(r["sent"] for r in self.requests),
                "candidates": tuple(p for p in pool.items() if not explicit or p.id in related),
                "citation_relations": tuple(edges.values()),
                "citation_expansion_stats": (stats,),
                "citation_failures": tuple(f"unresolved:{key}" for key in missing),
                "citation_added_candidate_ids": added,
            }
        )
