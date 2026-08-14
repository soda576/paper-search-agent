import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field

from paper_search.config import Settings
from paper_search.verification.provider import (
    SELECTOR_RESPONSE_SCHEMA_V2,
    selector_prompt_sha256,
)

P14_FLASH_MODEL = "deepseek-v4-flash"


class P14JudgeConfiguration(BaseModel):
    """Non-secret, reproducible configuration for every P14 Judge call."""

    schema_version: str = "p14-e4-judge-v2"
    selector_model: str = P14_FLASH_MODEL
    supervisor_model: str = P14_FLASH_MODEL
    crawler_model: str = P14_FLASH_MODEL
    selector_review_model: str = P14_FLASH_MODEL
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selector_response_schema_version: str = SELECTOR_RESPONSE_SCHEMA_V2
    judge_candidate_limit: int = Field(default=20, ge=1, le=100)
    output_strategy: Literal[
        "judge_accepted",
        "judge_top_k",
        "judge_union_e3",
        "judge_confidence",
    ] = "judge_accepted"
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=1, le=20)
    union_e3_top_k: int = Field(default=0, ge=0, le=5)
    max_model_tokens: int = Field(default=120_000, ge=1, le=120_000)
    selector_batch_size: int = Field(default=5, ge=1, le=20)
    selector_max_batches: int = Field(default=4, ge=1, le=4)
    selector_max_batch_output_tokens: int = Field(default=4_000, ge=100, le=4_000)
    selector_max_attempts_per_batch: int = Field(default=2, ge=1, le=2)
    selector_request_timeout_seconds: float = Field(default=240.0, ge=1.0, le=240.0)
    max_elapsed_ms: int = Field(default=600_000, ge=1, le=600_000)

    @classmethod
    def frozen(cls) -> "P14JudgeConfiguration":
        return cls(
            prompt_sha256=selector_prompt_sha256(SELECTOR_RESPONSE_SCHEMA_V2)
        )

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.model_dump(mode="json"))

    def accepts_record_fingerprint(self, fingerprint: str) -> bool:
        return fingerprint == self.fingerprint


def _fingerprint(payload: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def p14_flash_settings(settings: Settings) -> Settings:
    """Force the P14 role models without exposing or copying secret values."""
    return settings.model_copy(
        update={
            "selector_model": P14_FLASH_MODEL,
            "supervisor_model": P14_FLASH_MODEL,
            "crawler_model": P14_FLASH_MODEL,
            "selector_review_model": P14_FLASH_MODEL,
        }
    )
