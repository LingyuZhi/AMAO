# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 01:05
# @Author  : lingyu
# @Desc    : Run a fixed workflow evaluation or per-query search from YAML.

import argparse
import asyncio
import inspect
import json
import os
import shlex
import sys
from collections import deque
from contextlib import AsyncExitStack
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import httpx2
import yaml
from openai import AsyncOpenAI

from src.evaluation import Evaluator, WorkflowVersion
from src.llm import DEFAULT_MAX_CALLS, create_client, current_query_id
from src.orchestrator.propose import Orchestrator
from src.records import RunRecords
from src.search import SearchConfig, sample_queries, search_batch


def _api_key(name: str) -> str:
    """Prefer the process environment over the local .env entry."""
    if value := os.getenv(name):
        return value

    path = Path(__file__).with_name(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return value.strip().strip("'\"")
    raise ValueError(f"Set {name} in the environment or {path}")


def _client(config: dict, role: str) -> AsyncOpenAI:
    """Keep a separate offline response sequence for each role and query."""
    model = config[role]
    if not config["offline"]:
        return create_client(base_url=model["base_url"], api_key=_api_key(model["api_key_env"]))

    responses = config["offline_responses"]
    if role == "model":
        responses = {
            qid: reply if isinstance(reply, list) else [reply] for qid, reply in responses.items()
        }
    else:
        responses = responses[role]
    queues = {qid: deque(enumerate(replies, 1)) for qid, replies in responses.items()}

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        qid = current_query_id.get()
        if not queues.get(qid):
            raise ValueError(f"No offline response left for {model['name']} on {qid}")
        index, reply = queues[qid].popleft()
        if reply.get("timeout"):
            raise httpx2.ReadTimeout("Offline request timed out", request=request)
        message = {"role": "assistant", "content": reply["prediction"]}
        if "reasoning_content" in reply:
            message["reasoning_content"] = reply["reasoning_content"]
        response = {
            "id": f"chatcmpl-offline-{role}-{qid}-{index}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": reply.get("finish_reason", "stop"),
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


def _load_manifest(config: dict) -> dict:
    data = config["data"]
    manifest = json.loads(Path(data["manifest"]).read_text(encoding="utf-8"))
    query_ids = manifest["query_ids"]
    if (
        manifest["dataset"] != config["task"]
        or manifest["seed"] != data["seed"]
        or len(query_ids) != data["count"]
        or len(set(query_ids)) != len(query_ids)
    ):
        raise ValueError("Task, seed or count does not match the query manifest")
    if ("search" in config or "rerun_count" in data or "rerun_ids" in manifest) and (
        manifest["rerun_seed"] != data["rerun_seed"]
        or len(manifest["rerun_ids"]) != data["rerun_count"]
        or len(set(manifest["rerun_ids"])) != data["rerun_count"]
        or not set(manifest["rerun_ids"]).issubset(query_ids)
    ):
        raise ValueError("Rerun selection does not match the query manifest")
    return manifest


async def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.setdefault("concurrency", 4)
    offline = config.setdefault("offline", True)
    task = config["task"]
    records = RunRecords(task)
    print(records.run_dir, flush=True)
    async with AsyncExitStack() as stack:
        try:
            search = "search" in config
            roles = ("executor", "orchestrator") if search else ("model",)
            if not isinstance(offline, bool):
                raise ValueError("offline must be true or false")
            if any("api_key" in config[role] for role in roles):
                raise ValueError("Use api_key_env to specify a credential variable")
            max_calls = DEFAULT_MAX_CALLS
            if search:
                options = config["search"].copy()
                max_calls = options.pop("max_calls_per_workflow", DEFAULT_MAX_CALLS)
                settings = SearchConfig(**options)
                config["search"] = {**asdict(settings), "max_calls_per_workflow": max_calls}
            records.write_config(config, shlex.join(sys.orig_argv), offline=offline)

            benchmark_module = import_module(f"benchmarks.{task.lower()}")
            benchmark_cls = getattr(benchmark_module, f"{task}Benchmark")
            workflow = import_module(f"src.workflows.{config['workflow']}.workflow")
            version = WorkflowVersion("W0", workflow.Workflow)
            records.save_versions(
                benchmark_cls, version,
                chat_template=config.get("orchestrator", {}).get("chat_template"),
            )

            clients = {
                role: await stack.enter_async_context(_client(config, role)) for role in roles
            }
            data = config["data"]
            benchmark = benchmark_cls(data["path"])
            executor = "executor" if search else "model"
            model = config[executor]
            evaluator = Evaluator(
                benchmark, clients[executor], records, model["name"], model["decoding"],
                max_calls_per_workflow=max_calls,
            )
            if not search or "manifest" in data:
                manifest = _load_manifest(config)
                query_ids = manifest["query_ids"]
                if search or "rerun_ids" in manifest:
                    manifest["article_order"] = {
                        qid: benchmark.article_titles(qid) for qid in query_ids
                    }
                if not search:
                    problems = {qid: benchmark.build_problem(qid) for qid in query_ids}
                    records.write_queries(
                        manifest, problems, inspect.getsource(benchmark.build_problem)
                    )
            else:
                manifest = sample_queries(
                    benchmark,
                    seed=data["seed"],
                    rerun_seed=data["rerun_seed"],
                    count=data["count"],
                    rerun_count=data["rerun_count"],
                    acceptance_path=data["acceptance_path"],
                )
            if search:
                planner = config["orchestrator"]
                orchestrator = Orchestrator(
                    clients["orchestrator"], records, planner["name"], planner["decoding"]
                )
        except Exception as error:
            records.write_summary(
                {"status": "failed", "failure_reason": f"{type(error).__name__}: {error}"}
            )
            raise

        if search:
            await search_batch(
                orchestrator, evaluator, version, manifest,
                concurrency=config["concurrency"], config=settings,
            )
        else:
            await benchmark.evaluate_batch(
                query_ids, version, evaluator.evaluate, records, concurrency=config["concurrency"],
                rerun_ids=manifest.get("rerun_ids", ()),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    asyncio.run(run(parser.parse_args().config))
