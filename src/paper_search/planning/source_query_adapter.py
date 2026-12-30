from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryPurpose,
)

_NATIVE_METADATA_FILTERS = frozenset({"crossref"})


def adapt_query_text(
    provider: str,
    generated_query: GeneratedQuery,
    intent: ParsedSearchIntent,
) -> str:
    """Build a provider-safe search string without changing user constraints."""
    if generated_query.purpose is not QueryPurpose.PRIMARY:
        return generated_query.text

    semantic_query = (intent.semantic_query or "").strip()
    if not semantic_query:
        return generated_query.text

    parts = [semantic_query]
    if provider not in _NATIVE_METADATA_FILTERS:
        if provider != "semantic_scholar" and not (provider == "openalex" and len(intent.venues) == 1):
            parts.extend(_missing_terms(semantic_query, intent.venues))
        parts.extend(_missing_terms(" ".join(parts), intent.authors))
    return " ".join(parts)


def _missing_terms(text: str, values: tuple[str, ...]) -> tuple[str, ...]:
    normalized = text.casefold()
    return tuple(
        value.strip()
        for value in values
        if value.strip() and value.strip().casefold() not in normalized
    )
