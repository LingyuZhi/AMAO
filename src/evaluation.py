# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : Single-query workflow execution, scoring and token accounting.

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

from openai import AsyncOpenAI

from benchmarks.benchmark import BaseBenchmark
from .llm import DEFAULT_MAX_CALLS, CallLimitExceeded, ExecutionLLM
from .records import RunRecords
from .workflows.versions import WorkflowVersion


_branches: ContextVar[set[asyncio.Task] | None] = ContextVar("workflow_branches", default=None)


class _WorkflowTaskFactory:
    """Track tasks created by native asyncio.gather, including nested branches."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.previous = loop.get_task_factory()
        self.active = 0

    def __call__(self, loop, coro, **kwargs):
        if self.previous is None:
            task = asyncio.Task(coro, loop=loop, **kwargs)
        else:
            task = self.previous(loop, coro, **kwargs)
        branches = _branches.get()
        if branches is not None:
            branches.add(task)
            task.add_done_callback(branches.discard)
        return task


@asynccontextmanager
async def _workflow_tasks():
    # Concurrent evaluations share the loop, but each owns its own branches.
    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    if not isinstance(factory, _WorkflowTaskFactory):
        factory = _WorkflowTaskFactory(loop)
        loop.set_task_factory(factory)
    factory.active += 1
    branches = set()
    token = _branches.set(branches)
    try:
        yield
    finally:
        _branches.reset(token)
        try:
            # gather propagates the first error without cancelling its siblings.
            while branches:
                pending = tuple(branches)
                branches.clear()
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            factory.active -= 1
            if not factory.active:
                loop.set_task_factory(factory.previous)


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
    max_calls_per_workflow: int = DEFAULT_MAX_CALLS

    def __post_init__(self) -> None:
        if self.max_calls_per_workflow < 1:
            raise ValueError("max_calls_per_workflow must be positive")

    async def evaluate(
        self, query_id: str, version: WorkflowVersion, *, rerun_of: str | None = None
    ) -> dict:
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
            max_calls=self.max_calls_per_workflow,
        )
        execution = {
            **identity,
            "kind": "initial" if rerun_of is None else "rerun",
            "rerun_of": rerun_of,
            "prediction": None,
            "f1": None,
            "em": None,
            "failure_stage": None,
            "failure_reason": None,
        }
        stage = "benchmark"
        try:
            problem = self.benchmark.build_problem(query_id)
            stage = "workflow"
            async with _workflow_tasks():
                workflow = version.workflow_cls(llm)
                prediction = await workflow(problem)
            if llm.error is not None:
                raise llm.error
            if not llm.calls:
                raise ValueError("Workflow made no executor calls")
            if not isinstance(prediction, str):
                raise TypeError("Workflow must return a prediction string")

            stage = "scorer"
            execution["prediction"] = prediction
            execution.update(self.benchmark.score(query_id, prediction))
            execution["status"] = "success"
        except asyncio.CancelledError:
            execution["status"] = "cancelled"
            execution["failure_stage"] = stage
            execution["failure_reason"] = "Execution cancelled"
            raise
        except Exception as error:
            if llm.error is not None:
                error = llm.error
                if not isinstance(error, CallLimitExceeded):
                    stage = "executor"
            execution["status"] = "failed"
            execution["failure_stage"] = stage
            execution["failure_reason"] = f"{type(error).__name__}: {error}"
            if stage != "workflow":
                raise error
        finally:
            execution.update(_summarize_calls(llm.calls))
            self.records.write_execution(execution)
        return execution
