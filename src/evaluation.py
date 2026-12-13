# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : Single-query workflow execution, scoring and token accounting.

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from uuid import uuid4

from openai import AsyncOpenAI

from benchmarks.benchmark import BaseBenchmark
from .llm import ExecutionLLM
from .records import RunRecords


@dataclass(frozen=True)
class WorkflowVersion:
    node_id: str
    workflow_cls: Callable[[ExecutionLLM], Callable[[str], Awaitable[str]]]


def _summarize_calls(calls: list[dict]) -> dict:
    """Sum known counts and report cost in thousands of tokens when complete."""
    totals = {}
    for key in ("input_tokens", "output_tokens"):
        counts = [call[key] for call in calls if call[key] is not None]
        totals[key] = sum(counts) if counts or not calls else None

    complete = all(call["usage_complete"] for call in calls)
    cost = None
    if complete:
        cost = (totals["input_tokens"] + totals["output_tokens"]) / 1000
    return {
        "call_ids": [call["call_id"] for call in calls],
        **totals,
        "usage_complete": complete,
        "cost": cost,
    }


@dataclass
class Evaluator:
    benchmark: BaseBenchmark
    client: AsyncOpenAI
    records: RunRecords
    model: str
    decoding: dict = field(default_factory=dict)

    async def evaluate(self, query_id: str, version: WorkflowVersion) -> dict:
        identity = {
            "query_id": query_id,
            "node_id": version.node_id,
            "execution_id": str(uuid4()),
        }
        llm = ExecutionLLM(
            **identity,
            client=self.client,
            model=self.model,
            decoding=self.decoding,
            on_call=self.records.write_call,
        )
        execution = {
            **identity,
            "prediction": None,
            "f1": None,
            "em": None,
            "failure_reason": None,
        }
        try:
            problem = self.benchmark.build_problem(query_id)
            workflow = version.workflow_cls(llm)
            prediction = await workflow(problem)
            execution["prediction"] = prediction
            execution.update(self.benchmark.score(query_id, prediction))
            execution["status"] = "success"
        except asyncio.CancelledError:
            execution["status"] = "cancelled"
            execution["failure_reason"] = "Execution cancelled"
            raise
        except Exception as error:
            execution["status"] = "failed"
            execution["failure_reason"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            execution.update(_summarize_calls(llm.calls))
            self.records.write_execution(execution)
        return execution
