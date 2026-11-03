"""Data passed between stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        # BEIR convention: title and body are searched together.
        return f"{self.title} {self.text}".strip()


@dataclass(frozen=True)
class Hit:
    """One ranked result. Every stage reads and returns list[Hit]."""

    doc_id: str
    score: float
