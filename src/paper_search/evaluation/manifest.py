import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class DatasetManifestEntry(BaseModel):
    dataset_id: str = Field(min_length=1)
    role: Literal[
        "organizer_public",
        "external_validation",
        "external_test",
        "development",
        "frozen_public_test",
        "historically_exposed_test",
    ]
    source_url: HttpUrl
    upstream_split: Literal["public", "dev", "validation", "test"]
    upstream_version: str = Field(min_length=1)
    license: str = Field(min_length=1)
    local_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def validate_dataset_file(
    entry: DatasetManifestEntry,
    *,
    root: Path = Path("."),
) -> str:
    path = root / entry.local_path
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry.sha256:
        raise ValueError(
            f"dataset SHA-256 mismatch for {entry.dataset_id}: {digest}"
        )
    return digest
