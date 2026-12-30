from urllib.parse import quote

import httpx

from paper_search.citations.expander import RelatedPaper
from paper_search.citations.models import RelationType
from paper_search.literature.providers.semantic_scholar import (
    _FIELDS,
    SemanticScholarSource,
)
from paper_search.literature.sources import LiteratureSourceError
from paper_search.models import PaperCandidate
from paper_search.orchestration.budget import ApiCallLedger


class SemanticScholarCitationProvider:
    name = "semantic_scholar"

    def __init__(self, source: SemanticScholarSource) -> None:
        self.source = source

    @property
    def max_requests_per_seed(self) -> int:
        return self.source.request_attempt_limit

    async def related(
        self,
        seed: PaperCandidate,
        *,
        limit: int,
        ledger: ApiCallLedger,
        relation_type: RelationType = RelationType.REFERENCES,
    ) -> list[RelatedPaper]:
        identifier = self._identifier(seed)
        if identifier is None:
            raise LiteratureSourceError(
                "CITATION_SEED_UNRESOLVED",
                "Seed has no Semantic Scholar compatible identifier",
            )
        graph_base = self.source.settings.semantic_scholar_url.removesuffix(
            "/paper/search"
        )
        endpoint_name = (
            "citations"
            if relation_type is RelationType.CITED_BY
            else "references"
        )
        endpoint = f"{graph_base}/paper/{quote(identifier, safe='')}/{endpoint_name}"
        params = {
            "fields": _FIELDS,
            "limit": min(limit, 100),
        }
        headers = (
            {"x-api-key": self.source.settings.semantic_scholar_api_key}
            if self.source.settings.semantic_scholar_api_key
            else {}
        )
        timeout = httpx.Timeout(
            connect=self.source.settings.connect_timeout_seconds,
            read=self.source.settings.read_timeout_seconds,
            write=self.source.settings.read_timeout_seconds,
            pool=self.source.settings.connect_timeout_seconds,
        )
        async with httpx.AsyncClient(
            transport=self.source.transport,
            timeout=timeout,
            headers=headers,
            trust_env=False,
        ) as client:
            response = await self.source._request(
                client,
                endpoint,
                params,
                ledger=ledger,
                not_found_is_empty=True,
            )
        if response.status_code == 404:
            return []
        try:
            payload = response.json()
        except ValueError:
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE",
                "Semantic Scholar returned invalid citation data",
            ) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise LiteratureSourceError(
                "INVALID_PROVIDER_RESPONSE",
                "Semantic Scholar returned invalid citation data",
            )
        related: list[RelatedPaper] = []
        for item in payload["data"]:
            paper_field = (
                "citingPaper"
                if relation_type is RelationType.CITED_BY
                else "citedPaper"
            )
            cited = item.get(paper_field) if isinstance(item, dict) else None
            paper = (
                self.source._normalize(cited)
                if isinstance(cited, dict)
                else None
            )
            if paper is not None:
                related.append(
                    RelatedPaper(
                        paper=paper,
                        relation_type=relation_type,
                    )
                )
        return related

    @staticmethod
    def _identifier(seed: PaperCandidate) -> str | None:
        semantic_provenance = next(
            (
                item
                for item in seed.provenance
                if item.provider == "semantic_scholar"
            ),
            None,
        )
        if semantic_provenance is not None:
            return semantic_provenance.provider_work_id
        if seed.doi:
            return f"DOI:{seed.doi}"
        if seed.arxiv_id:
            return f"ARXIV:{seed.arxiv_id}"
        return None
