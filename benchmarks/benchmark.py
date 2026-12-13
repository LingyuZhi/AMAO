# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:15
# @Author  : lingyu
# @Desc    : Benchmark sampling, batch evaluation and task interfaces.

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from itertools import islice
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.evaluation import WorkflowVersion
    from src.records import RunRecords


def _sum_known(counts: Iterable[int | None]) -> int | None:
    known = [count for count in counts if count is not None]
    return sum(known) if known else None


def _summarize_batch(planned: int, executions: list[dict]) -> dict:
    """Keep partial token counts, but sum costs only over complete executions."""
    scored = [item for item in executions if item["status"] == "success"]
    complete = [item for item in executions if item["usage_complete"]]
    known_input = _sum_known(item["input_tokens"] for item in executions)
    known_output = _sum_known(item["output_tokens"] for item in executions)
    known_cost = None
    if complete:
        tokens = sum(item["input_tokens"] + item["output_tokens"] for item in complete)
        known_cost = tokens / 1000

    return {
        "planned_queries": planned,
        "not_started_queries": planned - len(executions),
        "scored_queries": len(scored),
        "failed_executions": sum(item["status"] == "failed" for item in executions),
        "cancelled_executions": sum(item["status"] == "cancelled" for item in executions),
        "mean_f1": fmean(item["f1"] for item in scored) if scored else None,
        "mean_em": fmean(item["em"] for item in scored) if scored else None,
        "cost_complete_executions": len(complete),
        "missing_usage_executions": len(executions) - len(complete),
        "known_input_tokens": known_input,
        "known_output_tokens": known_output,
        "known_total_tokens": _sum_known((known_input, known_output)),
        "known_cost": known_cost,
        "total_cost": known_cost if len(complete) == planned else None,
    }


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

    async def evaluate_batch(
        self,
        query_ids: Sequence[str],
        version: WorkflowVersion,
        evaluate: Callable[[str, WorkflowVersion], Awaitable[dict]],
        records: RunRecords,
        *,
        concurrency: int = 4,
    ) -> dict:
        """Run one workflow version on the ordered query list and save the summary."""
        remaining = iter(query_ids)
        pending = set()
        executions = []
        status = "success"
        failure_reason = None

        async def run_one(query_id: str) -> None:
            executions.append(await evaluate(query_id, version))

        try:
            if concurrency < 1:
                raise ValueError("concurrency must be positive")

            while True:
                for query_id in islice(remaining, concurrency - len(pending)):
                    pending.add(asyncio.create_task(run_one(query_id)))
                if not pending:
                    break

                done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                pending.difference_update(done)
        except (Exception, asyncio.CancelledError) as error:
            status = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
            failure_reason = f"{type(error).__name__}: {error}"
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            executions.extend(records.interrupted_executions)
            raise
        finally:
            summary = _summarize_batch(len(query_ids), executions)
            summary.update(status=status, failure_reason=failure_reason)
            records.write_summary(summary)
        return summary

    @abstractmethod
    def build_problem(self, query_id: str) -> str:
        """Return only the input visible to the workflow."""

    @abstractmethod
    def score(self, query_id: str, prediction: str) -> dict[str, float]:
        """Score the raw prediction against this sample's reference."""
