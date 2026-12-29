"""Settings, read once from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str):
    return field(default_factory=lambda: os.environ.get(f"PAPER_RAG_{name}", default))


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("PAPER_RAG_DATA_DIR", "data"))
    )
    model: str = _env("MODEL", "claude-opus-5-6")
    effort: str = _env("EFFORT", "medium")
    top_k: int = 10

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"
