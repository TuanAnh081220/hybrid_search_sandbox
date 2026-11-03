from __future__ import annotations

from abc import ABC, abstractmethod

from lab.common.types import Hit


class Fuser(ABC):
    """Merges several ranked lists into one (RRF, convex combination)."""

    name: str = "fuser"

    @abstractmethod
    def fuse(self, runs: list[list[Hit]], k: int) -> list[Hit]: ...
