import os
import re
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field

_RUNTIME_ENV_FIELDS = {
    "OPENALEX_API_KEY": "openalex_api_key",
    "SEMANTIC_SCHOLAR_API_KEY": "semantic_scholar_api_key",
    "NCBI_API_KEY": "ncbi_api_key",
    "NCBI_EMAIL": "ncbi_email",
    "SERPER_API_KEY": "serper_api_key",
    "SELECTOR_BASE_URL": "selector_base_url",
    "SELECTOR_API_KEY": "selector_api_key",
    "SELECTOR_MODEL": "selector_model",
    "SELECTOR_PROVIDER": "selector_provider",
    "SUPERVISOR_MODEL": "supervisor_model",
    "CRAWLER_MODEL": "crawler_model",
    "SELECTOR_REVIEW_MODEL": "selector_review_model",
    "RESEARCH_EMBEDDING_BASE_URL": "research_embedding_base_url",
    "RESEARCH_EMBEDDING_API_KEY": "research_embedding_api_key",
    "RESEARCH_EMBEDDING_MODEL": "research_embedding_model",
    "RESEARCH_EMBEDDING_DIMENSION": "research_embedding_dimension",
}
_KEY_FILE_LABELS = {
    "OPENALEX_API_KEY": re.compile(r"^openalex\s+apikey\b", re.IGNORECASE),
    "SEMANTIC_SCHOLAR_API_KEY": re.compile(
        r"^semantic[-\s]+scholar\s+apikey\b",
        re.IGNORECASE,
    ),
    "SERPER_API_KEY": re.compile(r"^serper\s+key\b", re.IGNORECASE),
    "SELECTOR_API_KEY": re.compile(r"^deepseek\b", re.IGNORECASE),
}
_DEFAULT_ROLE_MODELS = {
    "SELECTOR_MODEL": "deepseek-v4-flash",
    "SUPERVISOR_MODEL": "deepseek-v4-flash",
    "CRAWLER_MODEL": "deepseek-v4-flash",
    "SELECTOR_REVIEW_MODEL": "deepseek-v4-flash",
}


def _clean_secret_value(value: str) -> str:
    return value.strip().strip("\"'")


def _next_nonempty_line(lines: list[str], index: int) -> str | None:
    for line in lines[index + 1 :]:
        value = _clean_secret_value(line)
        if value:
            return value
    return None


def _discover_runtime_key_file() -> Path | None:
    configured = os.getenv("PAPER_SEARCH_KEY_FILE")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"PAPER_SEARCH_KEY_FILE does not exist: {path}"
            )
        return path
    for directory in (Path.cwd(), *Path.cwd().parents):
        runtime_config = directory / "data" / "runtime.env"
        if runtime_config.is_file():
            return runtime_config
        candidate = directory / "api-key.txt"
        if candidate.is_file():
            return candidate
    return None


def _parse_runtime_key_file(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    values: dict[str, str] = {}
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        assignment = re.match(
            r"^(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=\s*(.+)$",
            line,
        )
        if assignment and assignment.group(1) in _RUNTIME_ENV_FIELDS:
            values[assignment.group(1)] = _clean_secret_value(
                assignment.group(2)
            )
            continue
        for variable, label in _KEY_FILE_LABELS.items():
            if label.match(line):
                if value := _next_nonempty_line(lines, index):
                    values[variable] = value
                break
        base_url = re.match(
            r"^base_url\s*\(openai\)\s*[:=]?\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if base_url:
            values["SELECTOR_BASE_URL"] = _clean_secret_value(
                base_url.group(1)
            )
    if values.get("SELECTOR_API_KEY") and values.get("SELECTOR_BASE_URL"):
        for variable, model in _DEFAULT_ROLE_MODELS.items():
            values.setdefault(variable, model)
    return values


def parse_runtime_key_file(path: Path) -> dict[str, str]:
    """Read supported runtime values without exposing parser internals to callers."""
    return _parse_runtime_key_file(path)


def _runtime_key_file_settings() -> dict[str, str]:
    path = _discover_runtime_key_file()
    if path is None:
        return {}
    values = _parse_runtime_key_file(path)
    return {
        field: values[variable]
        for variable, field in _RUNTIME_ENV_FIELDS.items()
        if variable not in os.environ and variable in values
    }


class Settings(BaseModel):
    crossref_url: str = "https://api.crossref.org/works"
    openalex_url: str = "https://api.openalex.org/works"
    semantic_scholar_url: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    arxiv_url: str = "https://export.arxiv.org/api/query"
    pubmed_esearch_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    pubmed_esummary_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    serper_url: str = "https://google.serper.dev/search"
    semantic_scholar_api_key: str | None = Field(
        default_factory=lambda: os.getenv("SEMANTIC_SCHOLAR_API_KEY"), exclude=True, repr=False
    )
    openalex_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENALEX_API_KEY"), exclude=True, repr=False
    )
    ncbi_api_key: str | None = Field(
        default_factory=lambda: os.getenv("NCBI_API_KEY"), exclude=True, repr=False
    )
    serper_api_key: str | None = Field(
        default_factory=lambda: os.getenv("SERPER_API_KEY"), exclude=True, repr=False
    )
    selector_base_url: str | None = Field(
        default_factory=lambda: os.getenv("SELECTOR_BASE_URL")
    )
    selector_api_key: str | None = Field(
        default_factory=lambda: os.getenv("SELECTOR_API_KEY"), exclude=True, repr=False
    )
    selector_model: str | None = Field(
        default_factory=lambda: os.getenv("SELECTOR_MODEL")
    )
    selector_provider: str | None = Field(
        default_factory=lambda: os.getenv("SELECTOR_PROVIDER")
    )
    supervisor_model: str | None = Field(
        default_factory=lambda: os.getenv("SUPERVISOR_MODEL")
    )
    crawler_model: str | None = Field(
        default_factory=lambda: os.getenv("CRAWLER_MODEL")
    )
    selector_review_model: str | None = Field(
        default_factory=lambda: os.getenv("SELECTOR_REVIEW_MODEL")
    )
    # Full-text research uses a separate embedding service: the chat model and
    # the vector model may live on different endpoints with different keys.
    research_embedding_base_url: str | None = Field(
        default_factory=lambda: os.getenv("RESEARCH_EMBEDDING_BASE_URL")
    )
    research_embedding_api_key: str | None = Field(
        default_factory=lambda: os.getenv("RESEARCH_EMBEDDING_API_KEY"),
        exclude=True,
        repr=False,
    )
    research_embedding_model: str | None = Field(
        default_factory=lambda: os.getenv("RESEARCH_EMBEDDING_MODEL")
    )
    research_embedding_dimension: int = Field(default=0, ge=0, le=8192)
    selector_timeout_seconds: float = Field(default=45.0, gt=0, le=120)
    strong_model_timeout_seconds: float = Field(default=90.0, gt=0, le=180)
    ncbi_tool: str = "intelligent-paper-search"
    ncbi_email: str | None = Field(default_factory=lambda: os.getenv("NCBI_EMAIL"))
    user_agent: str = "IntelligentPaperSearch/0.1"
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 20.0
    source_candidate_limit: int = Field(default=50, ge=1, le=200)
    serper_result_limit: int = Field(default=10, ge=1, le=10)
    serper_max_pages: int = Field(default=5, ge=1, le=10)
    top_k: int = Field(default=10, ge=1, le=250)
    data_dir: Path = Path("data")
    source_snapshot_dir: Path | None = Field(
        default_factory=lambda: (
            Path(value)
            if (value := os.getenv("SOURCE_SNAPSHOT_DIR"))
            else None
        )
    )
    source_snapshot_mode: Literal["off", "record", "replay"] = Field(
        default_factory=lambda: os.getenv("SOURCE_SNAPSHOT_MODE", "off")
    )
    source_snapshot_retry_failures: bool = False
    semantic_reranker_model: str | None = Field(
        default_factory=lambda: os.getenv("SEMANTIC_RERANKER_MODEL")
    )
    semantic_reranker_max_candidates: int = Field(
        default=500,
        ge=1,
        le=1_000,
    )
    semantic_reranker_output_limit: int = Field(
        default=100,
        ge=1,
        le=500,
    )
    local_corpus_path: Path | None = Field(
        default_factory=lambda: (
            Path(value)
            if (value := os.getenv("LOCAL_PAPER_CORPUS_PATH"))
            else None
        )
    )

    @classmethod
    def for_runtime(cls, **overrides: Any) -> Self:
        values: dict[str, Any] = _runtime_key_file_settings()
        values.update(overrides)
        return cls(**values)
