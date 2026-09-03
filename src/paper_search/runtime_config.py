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
)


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
        provider = find_provider(
            stored.get("SELECTOR_PROVIDER") or detect_provider_id(settings.selector_base_url)
        )
        return RuntimeConfigRead(
            model_provider_configured=bool(
                settings.selector_base_url
                and settings.selector_api_key
                and (
                    settings.selector_model
                    or settings.supervisor_model
                    or settings.crawler_model
                )
            ),
            openalex_configured=bool(settings.openalex_api_key),
            semantic_scholar_configured=bool(settings.semantic_scholar_api_key),
            ncbi_configured=bool(settings.ncbi_api_key),
            ncbi_email_configured=bool(settings.ncbi_email),
            serper_configured=bool(settings.serper_api_key),
            restart_required=False,
            selector_provider=provider.id if provider else None,
            selector_base_url=settings.selector_base_url,
            selector_model=settings.selector_model,
            providers=_provider_catalog(),
        )

    def update(self, request: RuntimeConfigUpdate) -> RuntimeConfigRead:
        current = parse_runtime_key_file(self.path) if self.path.is_file() else {}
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
        }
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
