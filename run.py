# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 01:05
# @Author  : lingyu
# @Desc    : Load an experiment configuration and run a batch evaluation.

import argparse
import asyncio
import inspect
import json
import shlex
import sys
from importlib import import_module
from pathlib import Path

import httpx2
import yaml
from openai import AsyncOpenAI

from src.evaluation import Evaluator, WorkflowVersion
from src.llm import create_client
from src.records import RunRecords


def _offline_client(model: dict, responses: dict, problems: dict[str, str]) -> AsyncOpenAI:
    """Match fixed responses by public input, independent of request order."""
    by_problem = {problem: (qid, responses[qid]) for qid, problem in problems.items()}

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        qid, reply = by_problem[body["messages"][-1]["content"]]
        response = {
            "id": f"chatcmpl-offline-{qid}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply["prediction"]},
                    "finish_reason": "stop",
                }
            ],
            "usage": reply.get("usage"),
        }
        return httpx2.Response(200, json=response)

    return create_client(
        base_url=model["base_url"],
        api_key="offline",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    )


async def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.setdefault("concurrency", 4)
    task = config["task"]
    records = RunRecords(task)
    print(records.run_dir, flush=True)
    try:
        records.write_config(config, shlex.join(sys.orig_argv), offline=True)
        benchmark_module = import_module(f"benchmarks.{task.lower()}")
        benchmark_cls = getattr(benchmark_module, f"{task}Benchmark")
        workflow = import_module(f"src.workflows.{config['workflow']}.workflow")
        version = WorkflowVersion("W0", workflow.Workflow)
        records.save_versions(benchmark_cls, version)

        data = config["data"]
        manifest = json.loads(Path(data["manifest"]).read_text(encoding="utf-8"))
        query_ids = manifest["query_ids"]
        if (
            manifest["dataset"] != task
            or manifest["seed"] != data["seed"]
            or len(query_ids) != data["count"]
        ):
            raise ValueError("Task, seed or count does not match the query manifest")
        benchmark = benchmark_cls(data["path"])
        problems = {qid: benchmark.build_problem(qid) for qid in query_ids}
        records.write_queries(manifest, problems, inspect.getsource(benchmark.build_problem))

        model = config["model"]
        name = model["name"]
        decoding = model["decoding"]
        client = _offline_client(model, config["offline_responses"], problems)
    except Exception as error:
        records.write_summary(
            {"status": "failed", "failure_reason": f"{type(error).__name__}: {error}"}
        )
        raise

    async with client:
        evaluator = Evaluator(benchmark, client, records, name, decoding)
        await benchmark.evaluate_batch(
            query_ids, version, evaluator.evaluate, records, concurrency=config["concurrency"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    asyncio.run(run(parser.parse_args().config))
