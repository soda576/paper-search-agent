import asyncio
import hashlib
import json
from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, ValidationError

from paper_search.models import (
    PaperCandidate,
    PaperSummaryRead,
    SummaryBatchRead,
    SummaryStatus,
)
from paper_search.repository import SearchRepository, SummaryCacheRepository

SUMMARY_PROMPT_VERSION = "abstract-summary-v1"


class SummaryProviderError(RuntimeError):
    pass


class SummaryProviderResult(BaseModel):
    summaries: dict[UUID, str]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class SummaryProvider(Protocol):
    model: str

    async def summarize(self, papers: Sequence[PaperCandidate]) -> SummaryProviderResult: ...


class _WireSummary(BaseModel):
    paper_id: UUID
    summary: str = Field(min_length=1, max_length=240)


class _WireResponse(BaseModel):
    results: tuple[_WireSummary, ...]


class OpenAICompatibleSummaryProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"model={self.model!r}, api_key=<redacted>)"
        )

    async def summarize(self, papers: Sequence[PaperCandidate]) -> SummaryProviderResult:
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": min(2_000, 320 * len(papers)),
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是论文摘要压缩器。只能依据输入的标题和摘要，为每篇论文写1至2句、"
                        "60至100字的中文总结，说明研究问题、核心方法或主要贡献。禁止加入输入"
                        "未陈述的实验结果、数据、作者背景或全文事实。返回严格JSON对象："
                        '{"results":[{"paper_id":"UUID","summary":"..."}]}。'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "papers": [
                                {
                                    "paper_id": str(paper.id),
                                    "title": paper.title,
                                    "abstract": paper.abstract,
                                }
                                for paper in papers
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        if self.model == "deepseek-v4-flash":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["enable_thinking"] = False
        try:
            async with asyncio.timeout(self.timeout_seconds):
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
            if self.model == "deepseek-v4-flash" and body.get("model") != self.model:
                raise SummaryProviderError("SUMMARY_MODEL_MISMATCH")
            usage = body.get("usage") or {}
            message = body["choices"][0]["message"]
            if "reasoning_content" in message:
                raise SummaryProviderError("SUMMARY_REASONING_ENABLED")
            content = message["content"].strip()
            if content.startswith("```") and content.endswith("```"):
                content = content[3:-3].strip()
                if content.casefold().startswith("json"):
                    content = content[4:].strip()
            parsed = _WireResponse.model_validate(json.loads(content))
        except (TimeoutError, httpx.HTTPError) as error:
            raise SummaryProviderError("SUMMARY_PROVIDER_FAILED") from error
        except (AttributeError, KeyError, TypeError, ValueError, ValidationError) as error:
            raise SummaryProviderError("SUMMARY_SCHEMA_INVALID") from error
        expected = {paper.id for paper in papers}
        returned = {item.paper_id for item in parsed.results}
        if (
            returned != expected
            or any(
                not item.summary.strip()
                or sum(item.summary.count(mark) for mark in "。！？!?") > 2
                for item in parsed.results
            )
        ):
            raise SummaryProviderError("SUMMARY_SCHEMA_INVALID")
        return SummaryProviderResult(
            summaries={item.paper_id: item.summary.strip() for item in parsed.results},
            prompt_tokens=max(0, int(usage.get("prompt_tokens", 0))),
            completion_tokens=max(0, int(usage.get("completion_tokens", 0))),
        )


class PaperSummaryService:
    def __init__(
        self,
        searches: SearchRepository,
        cache: SummaryCacheRepository,
        provider: SummaryProvider | None,
    ) -> None:
        self.searches = searches
        self.cache = cache
        self.provider = provider

    async def summarize(self, search_id: UUID, paper_ids: list[UUID]) -> SummaryBatchRead | None:
        candidates = self.searches.all_results(search_id)
        if candidates is None:
            return None
        by_id = {paper.id: paper for paper in candidates}
        if any(paper_id not in by_id for paper_id in paper_ids):
            raise ValueError("PAPER_NOT_IN_SEARCH")
        ordered_ids = list(dict.fromkeys(paper_ids))
        items: dict[UUID, PaperSummaryRead] = {}
        misses: list[tuple[PaperCandidate, str]] = []
        for paper_id in ordered_ids:
            paper = by_id[paper_id]
            if not (paper.abstract or "").strip():
                items[paper_id] = PaperSummaryRead(
                    paper_id=paper_id,
                    status=SummaryStatus.ABSTRACT_UNAVAILABLE,
                )
                continue
            fingerprint = self._fingerprint(paper)
            if cached := self.cache.get(fingerprint):
                items[paper_id] = cached.model_copy(update={"cached": True})
            else:
                misses.append((paper, fingerprint))
        prompt_tokens = 0
        completion_tokens = 0
        provider_calls = 0
        if misses:
            if self.provider is None:
                for paper, _ in misses:
                    items[paper.id] = PaperSummaryRead(
                        paper_id=paper.id,
                        status=SummaryStatus.FAILED,
                        error_code="SUMMARY_UNAVAILABLE",
                    )
            else:
                provider_calls = 1
                try:
                    result = await self.provider.summarize([paper for paper, _ in misses])
                    prompt_tokens = result.prompt_tokens
                    completion_tokens = result.completion_tokens
                    for paper, fingerprint in misses:
                        summary = PaperSummaryRead(
                            paper_id=paper.id,
                            summary=result.summaries[paper.id],
                            status=SummaryStatus.COMPLETED,
                        )
                        self.cache.save(fingerprint, summary)
                        items[paper.id] = summary
                except (SummaryProviderError, KeyError) as error:
                    code = str(error) or "SUMMARY_PROVIDER_FAILED"
                    for paper, _ in misses:
                        items[paper.id] = PaperSummaryRead(
                            paper_id=paper.id,
                            status=SummaryStatus.FAILED,
                            error_code=code,
                        )
        return SummaryBatchRead(
            search_id=search_id,
            items=[items[paper_id] for paper_id in ordered_ids],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider_calls=provider_calls,
        )

    def cached(self, search_id: UUID, paper_ids: list[UUID]) -> SummaryBatchRead | None:
        candidates = self.searches.all_results(search_id)
        if candidates is None:
            return None
        by_id = {paper.id: paper for paper in candidates}
        if any(paper_id not in by_id for paper_id in paper_ids):
            raise ValueError("PAPER_NOT_IN_SEARCH")
        items: list[PaperSummaryRead] = []
        for paper_id in dict.fromkeys(paper_ids):
            paper = by_id[paper_id]
            if not (paper.abstract or "").strip():
                items.append(
                    PaperSummaryRead(
                        paper_id=paper_id,
                        status=SummaryStatus.ABSTRACT_UNAVAILABLE,
                    )
                )
                continue
            if cached := self.cached_for(paper):
                items.append(cached.model_copy(update={"cached": True}))
        return SummaryBatchRead(search_id=search_id, items=items)

    def cached_for(self, paper: PaperCandidate) -> PaperSummaryRead | None:
        return self.cache.get(self._fingerprint(paper))

    def _fingerprint(self, paper: PaperCandidate) -> str:
        abstract_hash = hashlib.sha256((paper.abstract or "").encode()).hexdigest()
        model = self.provider.model if self.provider else "unconfigured"
        value = f"{paper.id}:{abstract_hash}:{model}:{SUMMARY_PROMPT_VERSION}"
        return hashlib.sha256(value.encode()).hexdigest()
