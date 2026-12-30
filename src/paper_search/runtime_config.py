import os
import tempfile
from pathlib import Path

from paper_search.config import Settings, parse_runtime_key_file
from paper_search.models import (
    ModelProviderRead,
    RuntimeConfigRead,
    RuntimeConfigUpdate,
)
from paper_search.providers import MODEL_PROVIDERS, detect_provider_id, find_provider

_CONFIG_KEYS = (
    "SELECTOR_PROVIDER",
    "SELECTOR_BASE_URL",
    "SELECTOR_API_KEY",
    "SELECTOR_MODEL",
    "SUPERVISOR_MODEL",
    "CRAWLER_MODEL",
    "SELECTOR_REVIEW_MODEL",
    "OPENALEX_API_KEY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "NCBI_API_KEY",
    "NCBI_EMAIL",
    "SERPER_API_KEY",
    "RESEARCH_EMBEDDING_BASE_URL",
    "RESEARCH_EMBEDDING_API_KEY",
    "RESEARCH_EMBEDDING_MODEL",
    "RESEARCH_EMBEDDING_DIMENSION",
)

# Key-file variable -> Settings field, for reading values back without a restart.
_CONFIG_TO_FIELD = {
    "SELECTOR_BASE_URL": "selector_base_url",
    "SELECTOR_API_KEY": "selector_api_key",
    "SELECTOR_MODEL": "selector_model",
    "OPENALEX_API_KEY": "openalex_api_key",
    "SEMANTIC_SCHOLAR_API_KEY": "semantic_scholar_api_key",
    "NCBI_API_KEY": "ncbi_api_key",
    "NCBI_EMAIL": "ncbi_email",
    "SERPER_API_KEY": "serper_api_key",
    "RESEARCH_EMBEDDING_BASE_URL": "research_embedding_base_url",
    "RESEARCH_EMBEDDING_API_KEY": "research_embedding_api_key",
    "RESEARCH_EMBEDDING_MODEL": "research_embedding_model",
    # Dimension is an int, so it is read separately below rather than here.
}


def _provider_catalog() -> list[ModelProviderRead]:
    return [
        ModelProviderRead(
            id=preset.id,
            label=preset.label,
            description=preset.description,
            base_url=preset.base_url,
            models=list(preset.models),
            requires_api_key=preset.requires_api_key,
            local=preset.local,
            glyph=preset.glyph,
            color=preset.color,
        )
        for preset in MODEL_PROVIDERS
    ]


class RuntimeConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self, settings: Settings | None = None) -> RuntimeConfigRead:
        settings = settings or Settings.for_runtime()
        stored = parse_runtime_key_file(self.path) if self.path.is_file() else {}
        # Values written through `update` live in the key file; they must be
        # reflected without requiring a process restart.
        effective = settings.model_copy(
            update={
                key: stored[variable]
                for variable, key in _CONFIG_TO_FIELD.items()
                if stored.get(variable) and not getattr(settings, key, None)
            }
        )
        # The dimension is an integer rather than a string, so it needs its own
        # conversion; without it the saved value is written but never read back.
        stored_dimension = stored.get("RESEARCH_EMBEDDING_DIMENSION", "").strip()
        if stored_dimension.isdigit() and int(stored_dimension) > 0:
            effective = effective.model_copy(
                update={"research_embedding_dimension": int(stored_dimension)}
            )
        provider = find_provider(
            stored.get("SELECTOR_PROVIDER") or detect_provider_id(effective.selector_base_url)
        )
        return RuntimeConfigRead(
            model_provider_configured=bool(
                effective.selector_base_url
                and effective.selector_api_key
                and (
                    effective.selector_model
                    or effective.supervisor_model
                    or effective.crawler_model
                )
            ),
            openalex_configured=bool(effective.openalex_api_key),
            semantic_scholar_configured=bool(effective.semantic_scholar_api_key),
            ncbi_configured=bool(effective.ncbi_api_key),
            ncbi_email_configured=bool(effective.ncbi_email),
            serper_configured=bool(effective.serper_api_key),
            restart_required=False,
            selector_provider=provider.id if provider else None,
            selector_base_url=effective.selector_base_url,
            selector_model=effective.selector_model,
            # Embedding configuration is reported without ever echoing the key.
            research_embedding_base_url=effective.research_embedding_base_url,
            research_embedding_model=effective.research_embedding_model,
            research_embedding_dimension=effective.research_embedding_dimension,
            research_embedding_configured=bool(
                effective.research_embedding_base_url and effective.research_embedding_model
            ),
            providers=_provider_catalog(),
        )

    def update(self, request: RuntimeConfigUpdate) -> RuntimeConfigRead:
        current = parse_runtime_key_file(self.path) if self.path.is_file() else {}
        previous_url = current.get("SELECTOR_BASE_URL")
        if (
            request.selector_base_url
            and previous_url
            and request.selector_base_url.strip().rstrip("/") != previous_url.rstrip("/")
        ):
            current.pop("SELECTOR_API_KEY", None)
        submitted = {
            "SELECTOR_PROVIDER": request.selector_provider,
            "SELECTOR_BASE_URL": request.selector_base_url,
            "SELECTOR_API_KEY": request.selector_api_key,
            "SELECTOR_MODEL": request.selector_model,
            "OPENALEX_API_KEY": request.openalex_api_key,
            "SEMANTIC_SCHOLAR_API_KEY": request.semantic_scholar_api_key,
            "NCBI_API_KEY": request.ncbi_api_key,
            "NCBI_EMAIL": request.ncbi_email,
            "SERPER_API_KEY": request.serper_api_key,
            "RESEARCH_EMBEDDING_BASE_URL": request.research_embedding_base_url,
            "RESEARCH_EMBEDDING_API_KEY": request.research_embedding_api_key,
            "RESEARCH_EMBEDDING_MODEL": request.research_embedding_model,
        }
        if request.research_embedding_dimension:
            current["RESEARCH_EMBEDDING_DIMENSION"] = str(request.research_embedding_dimension)
        for key, value in submitted.items():
            if value is not None and (cleaned := value.strip()):
                current[key] = cleaned
        provider = find_provider(current.get("SELECTOR_PROVIDER"))
        if provider is not None:
            if provider.base_url:
                current.setdefault("SELECTOR_BASE_URL", provider.base_url)
            if provider.models:
                current.setdefault("SELECTOR_MODEL", provider.models[0])
        if request.selector_api_key and request.selector_api_key.strip():
            if provider is not None and provider.base_url:
                current.setdefault("SELECTOR_BASE_URL", provider.base_url)
                if provider.models:
                    current.setdefault("SELECTOR_MODEL", provider.models[0])
            else:
                current.setdefault("SELECTOR_BASE_URL", "https://api.deepseek.com")
                current.setdefault("SELECTOR_MODEL", "deepseek-v4-flash")
        model = current.get("SELECTOR_MODEL")
        if model and request.selector_model and request.selector_model.strip():
            current.update(
                {
                    "SUPERVISOR_MODEL": model,
                    "CRAWLER_MODEL": model,
                    "SELECTOR_REVIEW_MODEL": model,
                }
            )
        elif model and request.selector_api_key and request.selector_api_key.strip():
            current.setdefault("SUPERVISOR_MODEL", model)
            current.setdefault("CRAWLER_MODEL", model)
            current.setdefault("SELECTOR_REVIEW_MODEL", model)
        self._write(current)
        effective = Settings.for_runtime()
        return self.read(effective).model_copy(update={"restart_required": True})

    def initialize_from(self, source: Path) -> None:
        if self.path.is_file() and self.path.stat().st_size:
            return
        self._write(parse_runtime_key_file(source))

    def _write(self, values: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(f"{key}={values[key]}" for key in _CONFIG_KEYS if values.get(key))
        if content:
            content += "\n"
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
            temporary.chmod(0o600)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
