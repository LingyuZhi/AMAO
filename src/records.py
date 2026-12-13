# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : Run configuration, source snapshots, inputs and evaluation records.

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .evaluation import WorkflowVersion


class RunRecords:
    def __init__(self, task: str, root: str | Path = "runs") -> None:
        self.run_id = str(uuid4())
        self.run_dir = Path(root) / task / self.run_id
        self.run_dir.mkdir(parents=True)
        self.interrupted_executions: list[dict] = []

    def write_config(self, config: dict, command: str, *, offline: bool) -> None:
        run = {
            "run_id": self.run_id,
            "command": command,
            "offline": offline,
            "config": config,
        }
        self._write_json("run.json", run)

    def save_versions(self, benchmark_cls: type, version: WorkflowVersion) -> None:
        """Keep the exact sources used by the run, including uncommitted changes."""
        root = Path(__file__).resolve().parents[1]
        benchmark = Path(inspect.getfile(benchmark_cls)).relative_to(root)
        workflow = Path(inspect.getfile(version.workflow_cls)).relative_to(root)
        prompt = workflow.with_name("prompt.py")
        for path in (
            "run.py",
            "requirements.txt",
            "benchmarks/benchmark.py",
            benchmark,
            "src/evaluation.py",
            "src/llm.py",
            "src/records.py",
            workflow,
            prompt,
        ):
            target = self.run_dir / "code" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, target)

        versions = {
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "code": "code",
            "scorer": {
                "name": f"{benchmark_cls.__name__}.score",
                "source": f"code/{benchmark}",
            },
            "workflow": {
                "node_id": version.node_id,
                "depth": 0,
                "source": f"code/{workflow}",
                "prompt": f"code/{prompt}",
            },
        }
        self._write_json("versions.json", versions)

    def write_queries(self, manifest: dict, problems: dict[str, str], input_rule: str) -> None:
        queries = {**manifest, "input_processing": input_rule, "problems": problems}
        self._write_json("queries.json", queries)

    def write_call(self, call: dict) -> None:
        self._append("calls.jsonl", call)

    def write_execution(self, execution: dict) -> None:
        self._append("executions.jsonl", execution)
        # Failed and cancelled evaluations raise instead of returning their records.
        if execution["status"] in ("failed", "cancelled"):
            self.interrupted_executions.append(execution)

    def write_summary(self, summary: dict) -> None:
        self._write_json("summary.json", summary)

    def _write_json(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def _append(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
