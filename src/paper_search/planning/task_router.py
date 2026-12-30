import re

from paper_search.planning.models import ParsedSearchIntent, QueryTaskType
from paper_search.planning.query_generator import is_probable_title

_SURVEY_PATTERN = re.compile(
    r"\b(?:review|survey|systematic\s+review|meta-analysis)\b|综述|系统评价|元分析",
    flags=re.IGNORECASE,
)
_KNOWN_PAPER_PATTERNS = (
    re.compile(
        r"\b(?:which|what)\s+paper\s+(?:introduced|proposed|presented|developed|demonstrated)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:find|locate|identify|show)\s+(?:me\s+)?(?:the\s+)?(?:paper|article)"
        r"\s+(?:called|titled|named)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(?:哪篇|那篇|这篇).{0,24}论文"),
    re.compile(r"(?:题为|名为|标题是).{2,80}(?:论文|paper)?", flags=re.IGNORECASE),
    re.compile(r"\bthe\s+paper\b", flags=re.IGNORECASE),
    re.compile(r"\bthe\s+.{1,80}\s+paper\b", flags=re.IGNORECASE),
    re.compile(
        r"^(?!.*\b(?:find|papers|studies|research)\b)"
        r"[A-Za-z0-9^+.-]+(?:\s+[A-Za-z0-9^+.-]+){0,5}\s+paper$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^[A-Za-z0-9^+.-]+(?:\s+[A-Za-z0-9^+.-]+){0,5}\s+by\s+"
        r"[A-Z][A-Za-z.-]+(?:\s+et\s+al\.)?$",
    ),
)
_METADATA_PATTERN = re.compile(
    r"\b(?:papers?|articles?)\s+(?:written\s+)?by\b|"
    r"\b(?:papers?\s+)?cit(?:e|es|ing)\b|\bcitations?\b|\bco-authored\s+by\b|"
    r"作者(?:为|是|发表)|发表于|刊登于|期刊上的|会议上的",
    flags=re.IGNORECASE,
)
_AUTHOR_VENUE_PATTERN = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s+[A-Z]{2,}\s+papers?\b"
)


_SINGLE = re.compile(
    r"(?:哪篇|那篇|原始论文|原作|(?:首次|最早)?提出|查找.{0,10}(?:19|20)\d{2}\s*年.{2,70}并在|"
    r"\b(?:which|the)\b.{0,30}\bpaper\b|查找\s+[A-Za-z][\w-]+.{2,80}论文[：:])",
    re.I,
)
_GROUP = re.compile(
    r"综述|相关论文|系列论文|多篇|哪些|追加条件|引用.{0,20}的论文|\b(?:papers|survey|studies|articles)\b",
    re.I,
)


def described_work(intent: ParsedSearchIntent) -> bool:
    return (intent.task_type not in {QueryTaskType.SURVEY, QueryTaskType.METADATA_FILTER}
            and not _GROUP.search(intent.original_query) and bool(_SINGLE.search(intent.original_query)))


def original_description(intent: ParsedSearchIntent) -> bool:
    if (
        _GROUP.search(intent.original_query)
        or re.search(r"[二两三四五六七八九十百\d]\s*篇", intent.original_query)
        or intent.task_type in {QueryTaskType.SURVEY, QueryTaskType.METADATA_FILTER}
    ):
        return False
    return described_work(intent) or bool(re.match(
        r"find (?:a|the) .{0,48}?\bpaper\b|"
        r"查找\s*(?:[A-Z]+\s*)?(?:19|20)\d{2}\s*年?.*(?:使用|建模|不需要|进行|训练|采用|通过|用于).+的.{0,24}论文[。？?]?$",
        intent.original_query, re.I,
    ))


class QueryTaskRouter:
    def classify(
        self,
        intent: ParsedSearchIntent,
        suggested: QueryTaskType | None = None,
    ) -> QueryTaskType:
        query = intent.original_query
        if self._is_survey(intent):
            return QueryTaskType.SURVEY
        if self._is_metadata_only(intent):
            return QueryTaskType.METADATA_FILTER
        if self._is_known_paper(query):
            return QueryTaskType.KNOWN_PAPER
        if suggested in {
            QueryTaskType.KNOWN_PAPER,
            QueryTaskType.SURVEY,
            QueryTaskType.METADATA_FILTER,
        }:
            return QueryTaskType.PAPER_SET
        return suggested or QueryTaskType.PAPER_SET

    @staticmethod
    def _is_survey(intent: ParsedSearchIntent) -> bool:
        return (
            "review" in intent.publication_types
            or _SURVEY_PATTERN.search(intent.original_query) is not None
        )

    @staticmethod
    def _is_known_paper(query: str) -> bool:
        return is_probable_title(query) or any(
            pattern.search(query) is not None for pattern in _KNOWN_PAPER_PATTERNS
        )

    @staticmethod
    def _is_metadata_only(intent: ParsedSearchIntent) -> bool:
        has_metadata_signal = bool(
            intent.authors
            or intent.venues
            or _METADATA_PATTERN.search(intent.original_query)
            or _AUTHOR_VENUE_PATTERN.search(intent.original_query)
        )
        has_semantic_constraints = bool(
            intent.topics
            or intent.methods
            or intent.datasets
            or intent.modalities
        )
        return has_metadata_signal and not has_semantic_constraints
