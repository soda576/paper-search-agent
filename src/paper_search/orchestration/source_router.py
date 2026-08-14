from dataclasses import dataclass

from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryPurpose,
)

ARXIV_TERMS = frozenset(
    {
        "arxiv",
        "bert",
        "deep learning",
        "diffusion",
        "graph",
        "image",
        "llm",
        "machine learning",
        "neural",
        "pre-training",
        "preprint",
        "retrieval",
        "speech",
        "transformer",
        "vision",
        "人工智能",
        "物理",
        "计算机",
    }
)
PUBMED_TERMS = frozenset({"clinical", "medical", "biomedical", "trial", "医学", "临床", "生物"})
CROSSREF_TERMS = frozenset({"doi", "journal", "publisher", "期刊", "出版"})


@dataclass(frozen=True)
class RouteSelection:
    providers: tuple[str, ...]
    reasons: dict[str, str]


class SourceRouter:
    def select(self, intent: ParsedSearchIntent) -> RouteSelection:
        text = intent.original_query.casefold()
        providers = ["openalex", "semantic_scholar"]
        reasons = {
            "openalex": "broad scholarly coverage",
            "semantic_scholar": "broad relevance and citation metadata",
        }
        domain_rules = (
            ("pubmed", PUBMED_TERMS, "biomedical query"),
            ("crossref", CROSSREF_TERMS, "publication metadata query"),
            ("arxiv", ARXIV_TERMS, "preprint or technical query"),
        )
        for provider, terms, reason in domain_rules:
            if provider == "crossref" and (intent.venues or intent.authors):
                providers.append(provider)
                reasons[provider] = "explicit author or venue metadata"
                break
            if any(term in text for term in terms):
                providers.append(provider)
                reasons[provider] = reason
                break
        return RouteSelection(tuple(providers[:3]), reasons)

    def select_supplemental(
        self,
        intent: ParsedSearchIntent,
        query: GeneratedQuery,
    ) -> RouteSelection:
        if query.purpose in {QueryPurpose.TITLE, QueryPurpose.CITATION_SEED}:
            return RouteSelection(
                ("openalex",),
                {
                    "openalex": "fast partial-title match",
                },
            )
        text = f"{intent.original_query} {query.text}".casefold()
        if any(term in text for term in PUBMED_TERMS):
            return RouteSelection(
                ("pubmed", "arxiv", "semantic_scholar"),
                {
                    "pubmed": "focused biomedical expansion",
                    "arxiv": "biomedical preprint fallback",
                    "semantic_scholar": "complementary relevance expansion",
                },
            )
        if any(term in text for term in CROSSREF_TERMS):
            return RouteSelection(
                ("crossref", "openalex"),
                {
                    "crossref": "focused publication expansion",
                    "openalex": "complementary scholarly expansion",
                },
            )
        if any(term in text for term in ARXIV_TERMS):
            return RouteSelection(
                ("arxiv", "semantic_scholar"),
                {
                    "arxiv": "focused technical expansion",
                    "semantic_scholar": "complementary relevance expansion",
                },
            )
        return RouteSelection(
            ("semantic_scholar", "openalex"),
            {
                "semantic_scholar": "focused broad-relevance expansion",
                "openalex": "complementary scholarly expansion",
            },
        )

    @staticmethod
    def select_title_fallback() -> RouteSelection:
        return RouteSelection(
            ("semantic_scholar", "arxiv"),
            {
                "semantic_scholar": "title-match fallback",
                "arxiv": "preprint title fallback",
            },
        )
