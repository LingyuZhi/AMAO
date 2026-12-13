# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:15
# @Author  : lingyu
# @Desc    : Benchmark sampling and task interfaces.

import random
from abc import ABC, abstractmethod
from collections.abc import Collection
from pathlib import Path


class BaseBenchmark(ABC):
    def __init__(self, data_path: str | Path) -> None:
        self._samples = self._load_data(Path(data_path))

    @abstractmethod
    def _load_data(self, data_path: Path) -> dict[str, dict]:
        """Index samples by their original IDs in file order."""

    def sample_ids(
        self, count: int, seed: int, *, exclude_ids: Collection[str] = ()
    ) -> list[str]:
        population = [query_id for query_id in self._samples if query_id not in exclude_ids]
        return random.Random(seed).sample(population, count)

    @abstractmethod
    def build_problem(self, query_id: str) -> str:
        """Return only the input visible to the workflow."""

    @abstractmethod
    def score(self, query_id: str, prediction: str) -> dict[str, float]:
        """Score the raw prediction against this sample's reference."""
