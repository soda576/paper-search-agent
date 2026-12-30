import re
from typing import Protocol

from pydantic import BaseModel

from paper_search.planning.models import (
    GeneratedQuery,
    ParsedSearchIntent,
    QueryAnalysisTrace,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
)


class QueryAugmentation(BaseModel):
    title_hint: str | None = None
    task_type: QueryTaskType | None = None
    semantic_query: str | None = None
    topics: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    venues: tuple[str, ...] = ()
    year_from: int | None = None
    year_to: int | None = None
    citation_count_min: int | None = None
    publication_types: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    translations: tuple[str, ...] = ()
    topic_queries: tuple[str, ...] = ()
    method_queries: tuple[str, ...] = ()
    dataset_queries: tuple[str, ...] = ()
    analysis_trace: QueryAnalysisTrace | None = None


class QueryAugmenter(Protocol):
    async def augment(self, intent: ParsedSearchIntent) -> QueryAugmentation:
        raise NotImplementedError


def detect_query_language(text: str) -> QueryLanguage:
    has_cjk = any("\u4e00" <= character <= "\u9fff" for character in text)
    has_latin = any(character.isascii() and character.isalpha() for character in text)
    if has_cjk and has_latin:
        return QueryLanguage.MIXED
    return QueryLanguage.ZH if has_cjk else QueryLanguage.EN


def deterministic_search_variant(text: str) -> str | None:
    if detect_query_language(text) is QueryLanguage.EN:
        return None
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9.+-]*", text)
    ignored = {
        "about",
        "article",
        "articles",
        "find",
        "paper",
        "papers",
        "research",
        "study",
        "studies",
    }
    useful_tokens = [token for token in tokens if token.casefold() not in ignored]
    return " ".join(useful_tokens) or None


def citation_seed_query(text: str) -> str | None:
    english = re.search(
        r"\b(?:papers?|articles?|studies)\s+(?:that\s+)?cit(?:e|ing)\s+"
        r"(?:the\s+)?(?P<seed>.+?)"
        r"(?:\s+papers?)?(?=\s+(?:after|before|from|published|with)\b|$)",
        text,
        flags=re.IGNORECASE,
    )
    if english is not None:
        seed = re.sub(
            r"\s+(?:papers?)$",
            "",
            english["seed"].strip(),
            flags=re.IGNORECASE,
        )
        return seed or None
    chinese = re.search(
        r"(?:引用了|引用过)\s*(?P<seed>.+?)(?:的)?(?:论文|研究)",
        text,
    )
    if chinese is not None:
        return chinese["seed"].strip().removesuffix("的") or None
    return None


def is_probable_title(text: str) -> bool:
    if detect_query_language(text) is not QueryLanguage.EN or "?" in text:
        return False
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9.+-]*", text)
    if not 2 <= len(tokens) <= 16:
        return False
    search_cues = {"find", "paper", "papers", "research", "show", "study", "studies"}
    if any(token.casefold() in search_cues for token in tokens):
        return False
    capitalized = sum(token[0].isupper() for token in tokens)
    return capitalized / len(tokens) >= 0.6


class DeterministicQueryGenerator:
    def generate(
        self,
        intent: ParsedSearchIntent,
        augmentation: QueryAugmentation,
    ) -> tuple[GeneratedQuery, ...]:
        additions = (
            (QueryPurpose.TOPIC, augmentation.topic_queries),
            (QueryPurpose.METHOD, augmentation.method_queries),
            (QueryPurpose.DATASET, augmentation.dataset_queries),
            (QueryPurpose.TRANSLATION, augmentation.translations),
        )
        candidates = [(QueryPurpose.PRIMARY, intent.original_query)]
        citation_seed = citation_seed_query(intent.original_query)
        if citation_seed is not None:
            candidates.append((QueryPurpose.CITATION_SEED, citation_seed))
        elif (
            intent.task_type is QueryTaskType.KNOWN_PAPER
            and augmentation.semantic_query
        ):
            candidates.append((QueryPurpose.TOPIC, augmentation.semantic_query))
        else:
            search_variant = (
                None
                if intent.venues or augmentation.topic_queries
                else deterministic_search_variant(intent.original_query)
            )
            if search_variant is not None:
                candidates.append((QueryPurpose.TITLE, search_variant))
            elif is_probable_title(intent.original_query):
                candidates.append((QueryPurpose.TITLE, intent.original_query))
        for purpose, values in additions:
            candidates.extend((purpose, value.strip()) for value in values if value.strip())
        seen: set[tuple[str, bool]] = set()
        generated: list[GeneratedQuery] = []
        for purpose, text in candidates:
            normalized = " ".join(text.casefold().split())
            dedupe_key = (normalized, purpose is QueryPurpose.TITLE)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            generated.append(
                GeneratedQuery(
                    query_id=f"q{len(generated)}",
                    text=text,
                    language=detect_query_language(text),
                    purpose=purpose,
                )
            )
            if len(generated) == 12:
                break
        return tuple(generated)
