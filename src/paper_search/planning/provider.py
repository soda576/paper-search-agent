import json
import time
from asyncio import sleep
from datetime import date
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from paper_search.planning.models import (
    ParsedSearchIntent,
    QueryAnalysisTrace,
    QueryTaskType,
)
from paper_search.planning.query_generator import QueryAugmentation
from paper_search.planning.task_router import described_work
from paper_search.providers import response_model_matches


class StructuredQueryAnalysis(BaseModel):
    title_hint: str | None = None
    task_type: QueryTaskType | None = None
    semantic_query: str = Field(min_length=2, max_length=300)
    topics: tuple[str, ...] = Field(default=(), max_length=8)
    methods: tuple[str, ...] = Field(default=(), max_length=8)
    datasets: tuple[str, ...] = Field(default=(), max_length=8)
    modalities: tuple[str, ...] = Field(default=(), max_length=8)
    authors: tuple[str, ...] = Field(default=(), max_length=8)
    venues: tuple[str, ...] = Field(default=(), max_length=8)
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)
    citation_count_min: int | None = Field(default=None, ge=0)
    publication_types: tuple[
        Literal["journal", "conference", "review", "preprint"], ...
    ] = Field(default=(), max_length=4)
    exclusions: tuple[str, ...] = Field(default=(), max_length=8)
    translations: tuple[str, ...] = Field(default=(), max_length=4)
    topic_queries: tuple[str, ...] = Field(default=(), max_length=4)
    method_queries: tuple[str, ...] = Field(default=(), max_length=4)
    dataset_queries: tuple[str, ...] = Field(default=(), max_length=4)


class QueryAnalysisProviderError(RuntimeError):
    def __init__(
        self,
        *,
        error_type: str,
        safe_error_code: str,
        attempt_number: int,
        model: str,
        http_status: int | None = None,
    ) -> None:
        super().__init__(safe_error_code)
        self.error_type = error_type
        self.safe_error_code = safe_error_code
        self.attempt_number = attempt_number
        self.model = model
        self.http_status = http_status


class OpenAICompatibleQueryAugmenter:
    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 1_200,
        max_attempts: int = 3,
        retry_backoff_seconds: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
        reference_date: date | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.max_attempts = max_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self.transport = transport
        self.reference_date = reference_date or date.today()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"model={self.model!r}, api_key=<redacted>)"
        )

    async def augment(self, intent: ParsedSearchIntent) -> QueryAugmentation:
        started = time.monotonic()
        analysis, usage = await self._complete(
            self._supervisor_prompt() + (
                " For this description identifying one specific publication, return an additional "
                "title_hint containing its canonical title only if confident, otherwise null. "
                "A technique being replaced is context, not a method the paper must use."
                if described_work(intent) else ""
            ),
            {
                "query": intent.original_query,
                "reference_date": self.reference_date.isoformat(),
                "deterministic_constraints": {
                    "year_from": intent.year_from,
                    "year_to": intent.year_to,
                    "citation_count_min": intent.citation_count_min,
                    "publication_types": intent.publication_types,
                    "exclusions": intent.exclusions,
                },
            },
        )
        return QueryAugmentation(
            **analysis.model_dump(),
            analysis_trace=QueryAnalysisTrace(
                provider=self.name,
                model=self.model,
                prompt_tokens=usage[0],
                completion_tokens=usage[1],
                total_tokens=usage[0] + usage[1],
                elapsed_ms=int((time.monotonic() - started) * 1000),
                critic_applied=False,
                constraint_audit_applied=True,
            ),
        )

    async def _complete(
        self,
        system_prompt: str,
        user_payload: dict[str, object],
    ) -> tuple[StructuredQueryAnalysis, tuple[int, int]]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
        }
        if self.model == "deepseek-v4-flash":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["enable_thinking"] = False
        for attempt_number in range(1, self.max_attempts + 1):
            try:
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.timeout_seconds,
                ) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self._api_key}"},
                        json=payload,
                    )
                    response.raise_for_status()
                    body = response.json()
                content = body["choices"][0]["message"]["content"]
                analysis = self._parse(content)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                provider_error = QueryAnalysisProviderError(
                    error_type="HTTP_STATUS",
                    safe_error_code=f"HTTP_{status}",
                    attempt_number=attempt_number,
                    model=self.model,
                    http_status=status,
                )
                retryable = status == 429 or 500 <= status <= 599
            except httpx.TimeoutException:
                provider_error = QueryAnalysisProviderError(
                    error_type="TIMEOUT",
                    safe_error_code="REQUEST_TIMEOUT",
                    attempt_number=attempt_number,
                    model=self.model,
                )
                retryable = True
            except ValidationError:
                provider_error = QueryAnalysisProviderError(
                    error_type="SCHEMA",
                    safe_error_code="RESPONSE_SCHEMA_INVALID",
                    attempt_number=attempt_number,
                    model=self.model,
                )
                retryable = True
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                provider_error = QueryAnalysisProviderError(
                    error_type="PARSE",
                    safe_error_code="RESPONSE_PARSE_INVALID",
                    attempt_number=attempt_number,
                    model=self.model,
                )
                retryable = True
            except httpx.HTTPError:
                provider_error = QueryAnalysisProviderError(
                    error_type="TRANSPORT",
                    safe_error_code="REQUEST_TRANSPORT_FAILED",
                    attempt_number=attempt_number,
                    model=self.model,
                )
                retryable = False
            else:
                usage = body.get("usage") if isinstance(body, dict) else {}
                prompt_tokens = self._token_count(usage, "prompt_tokens")
                completion_tokens = self._token_count(usage, "completion_tokens")
                if self.model == "deepseek-v4-flash":
                    if not response_model_matches(
                        self.model, body.get("model"), self.base_url
                    ):
                        raise QueryAnalysisProviderError(
                            error_type="MODEL",
                            safe_error_code="MODEL_MISMATCH",
                            attempt_number=attempt_number,
                            model=self.model,
                        )
                    message = body["choices"][0]["message"]
                    if message.get("reasoning_content"):
                        raise QueryAnalysisProviderError(
                            error_type="REASONING",
                            safe_error_code="REASONING_ENABLED",
                            attempt_number=attempt_number,
                            model=self.model,
                        )
                    if prompt_tokens + completion_tokens <= 0:
                        raise QueryAnalysisProviderError(
                            error_type="USAGE",
                            safe_error_code="ZERO_USAGE",
                            attempt_number=attempt_number,
                            model=self.model,
                        )
                return analysis, (prompt_tokens, completion_tokens)
            if retryable and attempt_number < self.max_attempts:
                await sleep(self.retry_backoff_seconds * (2 ** (attempt_number - 1)))
                continue
            raise provider_error
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(content: object) -> StructuredQueryAnalysis:
        if not isinstance(content, str):
            raise ValueError("query analysis content must be a string")
        normalized = content.strip()
        if normalized.startswith("```") and normalized.endswith("```"):
            normalized = normalized[3:-3].strip()
            if normalized.casefold().startswith("json"):
                normalized = normalized[4:].strip()
        payload = json.loads(normalized)
        if isinstance(payload, dict) and set(payload) == {"analysis"}:
            payload = payload["analysis"]
        if not isinstance(payload, dict):
            raise ValueError("query analysis output must be an object")
        translations = payload.get("translations")
        if isinstance(translations, dict):
            payload["translations"] = [
                value for value in translations.values() if isinstance(value, str)
            ]
        publication_type_aliases = {
            "article": "journal",
            "journal article": "journal",
            "conference paper": "conference",
            "proceedings paper": "conference",
        }
        publication_types = payload.get("publication_types")
        if isinstance(publication_types, list):
            payload["publication_types"] = [
                publication_type_aliases.get(str(value).casefold(), value)
                for value in publication_types
            ]
        if isinstance(payload.get("task_type"), str):
            payload["task_type"] = payload["task_type"].upper()
        list_fields = (
            "topics",
            "methods",
            "datasets",
            "modalities",
            "authors",
            "venues",
            "publication_types",
            "exclusions",
            "translations",
            "topic_queries",
            "method_queries",
            "dataset_queries",
        )
        for field in list_fields:
            if isinstance(payload.get(field), str):
                payload[field] = [payload[field]]
        if not payload.get("semantic_query"):
            for field in ("topic_queries", "topics", "translations"):
                values = payload.get(field)
                if isinstance(values, list):
                    semantic_query = next(
                        (value for value in values if isinstance(value, str) and value.strip()),
                        None,
                    )
                    if semantic_query is not None:
                        payload["semantic_query"] = semantic_query
                        break
        return StructuredQueryAnalysis.model_validate(payload)

    @staticmethod
    def _token_count(usage: object, key: str) -> int:
        if not isinstance(usage, dict):
            return 0
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _supervisor_prompt() -> str:
        return (
            "You are the Supervisor for a bounded academic-search system. Analyze and audit "
            "the user query in one pass, then return exactly one corrected JSON object "
            "with these keys: task_type, semantic_query, topics, methods, datasets, modalities, "
            "authors, venues, year_from, year_to, publication_types, exclusions, "
            "citation_count_min, "
            "translations, topic_queries, method_queries, dataset_queries. Separate "
            "paper-content criteria from metadata. A named journal or conference such as "
            "Neurocomputing, Nature, ACL, or NeurIPS belongs in venues and must never be "
            "treated as a paper title. semantic_query must contain only the research topic "
            "in concise English, without years, venue names, authors, or instructions. "
            "All plural fields must be JSON arrays of strings. publication_types may contain "
            "only journal, conference, review, or preprint. translations must be an array. "
            "Generate at most three complementary English search queries. Preserve every "
            "explicit year, author, venue, citation-count threshold, publication type, "
            "and exclusion. Do not invent "
            "constraints or paper facts. task_type must be one of KNOWN_PAPER, PAPER_SET, "
            "SURVEY, or METADATA_FILTER. Resolve relative time expressions such as this "
            "year only from reference_date. Before returning, compare every field against the "
            "original query: restore omitted explicit constraints, remove unsupported inferred "
            "constraints, and keep named venues out of semantic_query and search queries. "
            "Deterministic constraints are authoritative and cannot be replaced. Use null for "
            "missing years and [] for missing lists. Do not explain."
        )
