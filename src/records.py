# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : Run configuration, source snapshots, inputs and evaluation records.

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .evaluation import WorkflowVersion
    from .search import SearchNode


def _summarize_usage(calls: dict[str, tuple[int | None, int | None]]) -> dict:
    """Sum each known direction, keeping a partial cost separate from the total."""
    inputs = [tokens for tokens, _ in calls.values() if tokens is not None]
    outputs = [tokens for _, tokens in calls.values() if tokens is not None]
    missing = [call_id for call_id, counts in calls.items() if None in counts]
    known_input = sum(inputs) if inputs or not calls else None
    known_output = sum(outputs) if outputs or not calls else None
    known = None
    if known_input is not None or known_output is not None:
        known = (known_input or 0) + (known_output or 0)
    known_cost = known / 1000 if known is not None else None
    return {
        "call_count": len(calls),
        "known_input_tokens": known_input,
        "known_output_tokens": known_output,
        "known_total_tokens": known,
        "known_cost": known_cost,
        "total_cost": None if missing else known_cost,
        "missing_usage_call_ids": missing,
    }


class RunRecords:
    def __init__(self, task: str, root: str | Path = "runs") -> None:
        self.run_id = str(uuid4())
        self.run_dir = Path(root) / task / self.run_id
        self.run_dir.mkdir(parents=True)
        self.interrupted_executions: list[dict] = []
        self._interrupted_calls: dict[str, str] = {}

    def write_config(self, config: dict, command: str, *, offline: bool) -> None:
        run = {
            "run_id": self.run_id,
            "round_id": config.get("round_id", 1),
            "command": command,
            "offline": offline,
            "config": config,
        }
        self._write_json("run.json", run)

    def save_versions(
        self, benchmark_cls: type, version: WorkflowVersion, *, chat_template: str | None = None
    ) -> None:
        """Keep the exact sources used by the run, including uncommitted changes."""
        root = Path(__file__).resolve().parents[1]
        benchmark = Path(inspect.getfile(benchmark_cls)).relative_to(root)
        workflow = Path(inspect.getfile(version.workflow_cls)).relative_to(root)
        prompt = workflow.with_name("prompt.py")
        for path in (
            "run.py",
            "tools/replay.py",
            "tools/report.py",
            "requirements.txt",
            "benchmarks/benchmark.py",
            benchmark,
            "src/evaluation.py",
            "src/llm.py",
            "src/records.py",
            "src/search.py",
            "src/orchestrator/prompt.py",
            "src/orchestrator/propose.py",
            "src/workflows/operators.py",
            "src/workflows/versions.py",
            workflow,
        ):
            target = self.run_dir / "code" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, target)

        versions = {
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "code": "code",
            "operators": {"source": "code/src/workflows/operators.py"},
            "orchestrator": {
                "source": "code/src/orchestrator/propose.py",
                "prompt": "code/src/orchestrator/prompt.py",
            },
            "scorer": {
                "name": f"{benchmark_cls.__name__}.score",
                "source": f"code/{benchmark}",
            },
            "workflow": {
                "node_id": version.node_id,
                "depth": 0,
                "source": f"code/{workflow}",
                "prompt": None,
            },
        }
        if (root / prompt).is_file():
            shutil.copyfile(root / prompt, self.run_dir / "code" / prompt)
            versions["workflow"]["prompt"] = f"code/{prompt}"
        if chat_template:
            target = "code/chat_template.jinja"
            shutil.copyfile(chat_template, self.run_dir / target)
            versions["orchestrator"]["chat_template"] = target
        self._write_json("versions.json", versions)

    def write_queries(self, manifest: dict, problems: dict[str, str], input_rule: str) -> None:
        queries = {**manifest, "input_processing": input_rule, "problems": problems}
        self._write_json("queries.json", queries)

    def write_call(self, call: dict) -> None:
        self._append("calls.jsonl", call)
        if call["role"] == "orchestrator" and call["status"] != "success":
            self._interrupted_calls[call["proposal_id"]] = call["call_id"]

    def write_proposal(self, proposal: dict) -> None:
        # Interrupted requests and executions write their records before raising.
        if proposal["call_id"] is None:
            proposal["call_id"] = self._interrupted_calls.pop(proposal["proposal_id"], None)
        if proposal["candidate_id"] is not None and proposal["execution_id"] is None:
            for execution in self.interrupted_executions:
                if (
                    execution["query_id"] == proposal["query_id"]
                    and execution["node_id"] == proposal["candidate_id"]
                ):
                    proposal["execution_id"] = execution["execution_id"]
                    break
        self._append("proposals.jsonl", proposal)

    def write_node(
        self,
        query_id: str,
        node: SearchNode,
        *,
        parent_id: str | None = None,
        proposal_id: str | None = None,
    ) -> None:
        record = {
            "tree_id": query_id,
            "query_id": query_id,
            "node_id": node.version.node_id,
            "parent_id": parent_id,
            "depth": node.depth,
            "workflow": node.version.workflow,
            "prompt": node.version.prompt,
            "proposal_id": proposal_id,
            "execution_id": node.execution["execution_id"],
        }
        self._append("nodes.jsonl", record)

    def write_execution(self, execution: dict) -> None:
        self._append("executions.jsonl", execution)
        # The batch already receives failed candidates through evaluate's return value.
        if execution["status"] == "cancelled" or (
            execution["status"] == "failed" and execution["failure_stage"] != "workflow"
        ):
            self.interrupted_executions.append(execution)

    def write_summary(self, summary: dict) -> None:
        self._write_json("summary.json", summary)

    def search_summary(self, manifest: dict, trees: dict[str, dict]) -> dict:
        """Account for completed, failed and cancelled work from the settled logs."""
        executions = {row["execution_id"]: row for row in self._rows("executions.jsonl")}
        statuses = {"initial": Counter(), "rerun": Counter()}
        outcomes = Counter()
        rejections = Counter()
        unadmitted = set()
        for tree in trees.values():
            tree["proposal_outcomes"] = Counter()
            tree["initial_count"] = 0
            tree["rerun_count"] = 0
        for row in executions.values():
            statuses[row["kind"]][row["status"]] += 1
            if row["query_id"] in trees:
                trees[row["query_id"]][row["kind"] + "_count"] += 1
        for proposal in self._rows("proposals.jsonl"):
            outcome = proposal["outcome"]
            outcomes[outcome] += 1
            trees[proposal["query_id"]]["proposal_outcomes"][outcome] += 1
            if proposal["rejection_reason"]:
                rejections[proposal["rejection_reason"]] += 1
            if proposal["execution_id"] and outcome != "added":
                unadmitted.add(proposal["execution_id"])

        usage = {"orchestrator": {}, "initial": {}, "rerun": {}}
        unadmitted_usage = {}
        for call in self._rows("calls.jsonl"):
            execution_id = call.get("execution_id")
            kind = "orchestrator" if execution_id is None else executions[execution_id]["kind"]
            counts = (call["input_tokens"], call["output_tokens"])
            usage[kind][call["call_id"]] = counts
            if execution_id in unadmitted:
                unadmitted_usage[call["call_id"]] = counts

        queries_path = self.run_dir / "queries.json"
        queries = {}
        if queries_path.exists():
            queries = json.loads(queries_path.read_text(encoding="utf-8"))
        roots = queries.get("roots", {})
        return {
            "planned_queries": len(manifest["query_ids"]),
            "not_started_query_ids": [qid for qid in manifest["query_ids"] if qid not in roots],
            "valid_root_count": len(trees),
            "O_med": queries.get("O_med"),
            "missing_usage_ids": [
                qid for qid, root in roots.items() if not root["usage_complete"]
            ],
            "failure_reasons": {
                qid: root["failure_reason"] for qid, root in roots.items() if root["failure_reason"]
            },
            "trees": trees,
            "node_count": sum(tree["node_count"] for tree in trees.values()),
            "proposal_count": outcomes.total(),
            "proposal_outcomes": dict(outcomes),
            "rejection_reasons": dict(rejections),
            "execution_count": len(executions),
            "initial_count": statuses["initial"].total(),
            "rerun_count": statuses["rerun"].total(),
            "execution_statuses": statuses,
            "missing_usage_execution_ids": [
                row["execution_id"] for row in executions.values() if not row["usage_complete"]
            ],
            "planned_reruns": sum(
                trees[qid]["node_count"] for qid in manifest["rerun_ids"] if qid in trees
            ),
            "usage": {kind: _summarize_usage(calls) for kind, calls in usage.items()},
            "unadmitted_candidates": {
                "count": len(unadmitted),
                "execution_ids": sorted(unadmitted),
                "usage": _summarize_usage(unadmitted_usage),
            },
        }

    def _rows(self, filename: str) -> Iterator[dict]:
        path = self.run_dir / filename
        if path.exists():
            with path.open(encoding="utf-8") as file:
                for line in file:
                    yield json.loads(line)

    def _write_json(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def _append(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
