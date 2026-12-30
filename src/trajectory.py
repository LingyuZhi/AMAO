# -*- coding: utf-8 -*-
# @Date    : 30/12/2026 10:06
# @Author  : lingyu
# @Desc    : Extract labeled trajectories and summary statistics from completed searches.

from __future__ import annotations

import json
import shlex
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from pathlib import Path
from runpy import run_path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows.versions import WorkflowVersion, WorkflowVersions


@dataclass
class QueryRecords:
    """Keep the original IDs and log order within one query."""

    query_id: str
    query: str
    stop_reason: str | None
    failure_reason: str | None
    nodes: dict[str, dict]
    proposals: dict[str, dict]
    executions: dict[str, dict]


@dataclass(frozen=True)
class EditEdge:
    """Keep the parsed edit separate from the assembled workflow sources."""

    parent: WorkflowVersion
    child: WorkflowVersion
    proposal_id: str
    action: dict[str, str]


@dataclass
class SearchRun:
    manifest: dict
    queries: dict[str, QueryRecords]

    @property
    def trees(self) -> list[QueryRecords]:
        """Only queries with an admitted root contribute trajectories."""
        return [query for query in self.queries.values() if query.nodes]

    @cached_property
    def _workflows(self) -> tuple[WorkflowVersion, type[WorkflowVersions]]:
        """Import the saved assembly rules and root under a run-specific package."""
        versions = self.manifest["versions"]
        code = versions["code"]
        workflow = versions["workflow"]
        source = Path(workflow["source"]).relative_to(code).with_suffix("")
        package = ModuleType(f"_amao_{self.manifest['run_id']}")
        package.__path__ = [str(Path(self.manifest["source_dir"]) / code)]
        sys.modules[package.__name__] = package
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            rules = import_module(".src.workflows.versions", package.__name__)
            module = import_module("." + ".".join(source.parts), package.__name__)
            root = rules.WorkflowVersion(workflow["node_id"], module.Workflow)
            # The root inspects its defining module on the first source lookup.
            _ = root.workflow
            return root, rules.WorkflowVersions
        finally:
            sys.dont_write_bytecode = previous
            for name in list(sys.modules):
                if name == package.__name__ or name.startswith(package.__name__ + "."):
                    del sys.modules[name]

    def rebuild_edges(self, query_id: str) -> dict[str, EditEdge]:
        """Replay each admitted edit once, keyed by child ID in insertion order."""
        query = self.queries[query_id]
        root, factory = self._workflows
        versions = factory()
        admitted = {}
        edges = {}
        for node_id, node in query.nodes.items():
            parent_id = node.get("parent_id")
            pid = node.get("proposal_id")
            label = f"{self.manifest['run_id']} {query_id} {parent_id} -> {node_id} ({pid})"
            if node_id == root.node_id:
                if parent_id is not None or pid is not None:
                    raise ValueError(f"{label}: root has an incoming edit")
                version = root
            else:
                if parent_id not in admitted:
                    raise ValueError(f"{label}: missing parent")
                parent = admitted[parent_id]
                proposal = query.proposals.get(pid)
                if proposal is None:
                    raise ValueError(f"{label}: missing proposal")
                if proposal["outcome"] != "added":
                    raise ValueError(f"{label}: expected added proposal, got {proposal['outcome']}")
                if (proposal["parent_id"], proposal["candidate_id"]) != (parent_id, node_id):
                    raise ValueError(f"{label}: proposal links different nodes")
                action = proposal.get("action")
                if not isinstance(action, dict) or not all(
                    isinstance(action.get(key), str) for key in ("modification", "graph", "prompt")
                ):
                    raise ValueError(f"{label}: incomplete edit action")
                try:
                    version = versions.apply(parent, action, node_id=node_id)
                except ValueError as error:
                    raise ValueError(f"{label}: {error}") from error
                edges[node_id] = EditEdge(parent, version, pid, action)

            for field in ("workflow", "prompt"):
                if getattr(version, field) != node.get(field):
                    raise ValueError(f"{label}: reconstructed {field} differs from saved node")
            admitted[node_id] = version
        return edges

    def node_evaluations(self, query_id: str) -> dict[str, dict]:
        """Group each admitted node's first execution and its diagnostic reruns."""
        query = self.queries[query_id]
        groups = {}
        for node_id, node in query.nodes.items():
            eid = node.get("execution_id")
            initial = query.executions.get(eid)
            label = f"{self.manifest['run_id']} {query_id} {node_id} ({eid})"
            if initial is None:
                raise ValueError(f"{label}: missing initial execution")
            if (
                initial["node_id"] != node_id or initial["kind"] != "initial"
                or initial["status"] != "success" or not initial["usage_complete"]
                or initial["f1"] is None or initial["em"] is None
            ):
                raise ValueError(f"{label}: invalid initial execution")
            groups[node_id] = [initial]

        for execution in query.executions.values():
            if execution["kind"] != "rerun":
                continue
            group = groups.get(execution["node_id"])
            if not group or execution["rerun_of"] != group[0]["execution_id"]:
                raise ValueError(
                    f"{self.manifest['run_id']} {query_id} {execution['node_id']}: "
                    f"rerun {execution['execution_id']} cannot link to {execution['rerun_of']}"
                )
            group.append(execution)
        return {node_id: _node_evaluation(group) for node_id, group in groups.items()}

    def action_paths(self, query_id: str) -> dict[str, dict]:
        """Build one root-to-STOP sequence per terminal in node insertion order."""
        run_id = self.manifest["run_id"]
        query = self.queries[query_id]
        edges = self.rebuild_edges(query_id)
        stops = defaultdict(list)
        for pid, proposal in query.proposals.items():
            if proposal["outcome"] == "stop":
                parent_id = proposal["parent_id"]
                if parent_id not in query.nodes:
                    raise ValueError(f"{run_id} {query_id} {pid}: missing STOP parent {parent_id}")
                stops[parent_id].append(pid)

        paths = {}
        occurrences = Counter()
        for terminal_id in query.nodes:
            path = [terminal_id]
            while path[-1] in edges:
                edge = edges[path[-1]]
                path.append(edge.parent.node_id)
                occurrences[edge.proposal_id] += 1
            path.reverse()
            paths[terminal_id] = path

        def steps_for(path: list[str]) -> list[dict]:
            steps = []
            history = []
            for t, node_id in enumerate(path):
                node = query.nodes[node_id]
                state = {
                    "workflow": node["workflow"],
                    "prompt": node["prompt"],
                    "history": history.copy(),
                }
                provenance = {"node_id": node_id}
                if node_id == path[-1]:
                    action = {"type": "STOP"}
                    provenance.update(
                        stop_source="model" if stops[node_id] else "endpoint",
                        stop_proposal_ids=stops[node_id],
                    )
                else:
                    edge = edges[path[t + 1]]
                    action = {"type": "EDIT", **edge.action}
                    provenance.update(
                        child_node_id=edge.child.node_id,
                        proposal_id=edge.proposal_id,
                        trajectory_occurrences=occurrences[edge.proposal_id],
                    )
                    history.append(edge.action["modification"])
                steps.append({"t": t, "state": state, "action": action, "provenance": provenance})
            return steps

        return {
            terminal_id: {
                "trajectory_id": f"{run_id}:{query_id}:{terminal_id}",
                "run_id": run_id,
                "query_id": query_id,
                "query": query.query,
                "terminal_node_id": terminal_id,
                "depth": len(path) - 1,
                "steps": steps_for(path),
            }
            for terminal_id, path in paths.items()
        }

    def trajectories(self, query_id: str) -> dict[str, dict]:
        """Label each path with per-node evaluations and its own undiscounted returns."""
        evaluations = self.node_evaluations(query_id)
        paths = self.action_paths(query_id)
        for path in paths.values():
            rtg = [0, 0]
            for step in reversed(path["steps"]):
                evaluation = evaluations[step["provenance"]["node_id"]]
                reward = [0, 0]
                if step["action"]["type"] == "STOP":
                    reward = [evaluation["mean_f1"], -evaluation["mean_cost"]]
                rtg = [reward[0] + rtg[0], reward[1] + rtg[1]]
                step.update(evaluation=evaluation, reward=reward, rtg=rtg)
        return paths

    def iter_trajectories(self) -> Iterator[dict]:
        """Keep the sampled query order and each tree's node insertion order."""
        for tree in self.trees:
            yield from self.trajectories(tree.query_id).values()

    def summary(self, trajectories: Iterable[dict] | None = None) -> dict:
        """Summarize a full run, reusing its labeled trajectories when available."""
        if trajectories is None:
            trajectories = self.iter_trajectories()

        run_id = self.manifest["run_id"]
        terminals = {qid: {} for qid in self.queries}
        depths = Counter()
        edits = {}
        stop_sources = Counter()
        stop_proposals = 0
        executions = {}
        for path in trajectories:
            qid, node_id = path["query_id"], path["terminal_node_id"]
            if path["run_id"] != run_id:
                raise ValueError(f"{run_id}: trajectory belongs to run {path['run_id']}")
            if node_id in terminals[qid]:
                raise ValueError(f"{run_id} {qid}: repeated terminal {node_id}")

            steps = path["steps"]
            depths[path["depth"]] += 1
            # Each non-root terminal contributes its incoming edit exactly once.
            if path["depth"]:
                edit = steps[-2]["provenance"]
                edits[edit["proposal_id"]] = edit["trajectory_occurrences"]
            stop = steps[-1]["provenance"]
            stop_sources[stop["stop_source"]] += 1
            stop_proposals += len(stop["stop_proposal_ids"])

            # Every node is a terminal once, even when it starts many longer paths.
            evaluation = steps[-1]["evaluation"]
            terminals[qid][node_id] = {
                "mean_f1": evaluation["mean_f1"],
                "mean_cost": evaluation["mean_cost"],
            }
            for row in evaluation["executions"]:
                executions[row["execution_id"]] = row

        for qid, group in terminals.items():
            if group.keys() != self.queries[qid].nodes.keys():
                raise ValueError(f"{run_id} {qid}: terminals do not match the search nodes")
        root_id = self.manifest["versions"]["workflow"]["node_id"]
        edit_steps = sum(edits.values())
        points = [point for group in terminals.values() for point in group.values()]
        return {
            "run_id": run_id,
            "planned_queries": len(self.queries),
            "valid_trees": len(self.trees),
            "unbuilt_queries": {
                qid: query.failure_reason for qid, query in self.queries.items() if not query.nodes
            },
            "trajectory_count": len(points),
            "root_stops": depths[0],
            "depth_distribution": {str(d): depths[d] for d in sorted(depths)},
            "decision_steps": edit_steps + len(points),
            "edit_steps": edit_steps,
            "stop_steps": stop_sources.total(),
            "unique_edits": len(edits),
            "trajectory_occurrences": edits,
            "stop_proposals": stop_proposals,
            "stop_sources": {source: stop_sources[source] for source in ("model", "endpoint")},
            "endpoint_distribution": {
                key: _distribution([p[key] for p in points]) for key in ("mean_f1", "mean_cost")
            },
            "execution_count": len(executions),
            "included_executions": sum(row["included"] for row in executions.values()),
            "reruns": _rerun_summary(executions),
            "queries": {
                qid: {
                    "terminal_count": len(group),
                    "root_stops": int(root_id in group),
                    "terminals": group,
                    "pareto_front": _pareto_front(group),
                }
                for qid, group in terminals.items()
            },
        }


def _distribution(values: list[float]) -> dict:
    return {
        "n": len(values),
        "min": min(values),
        "median": median(values),
        "mean": fmean(values),
        "max": max(values),
    }


def _pareto_front(terminals: dict[str, dict]) -> list[str]:
    """Keep ties in node insertion order, comparing only terminals of this query."""
    points = {key: (p["mean_f1"], p["mean_cost"]) for key, p in terminals.items()}
    return [
        node_id for node_id, (f1, cost) in points.items()
        if not any(
            y >= f1 and c <= cost and (y > f1 or c < cost)
            for y, c in points.values()
        )
    ]


def _rerun_summary(executions: dict[str, dict]) -> dict:
    reruns = [row for row in executions.values() if row["kind"] == "rerun"]
    differences = []
    for repeat in reruns:
        first = executions[repeat["rerun_of"]]
        if all(row["status"] == "success" and row["usage_complete"] for row in (first, repeat)):
            differences.append(abs(repeat["f1"] - first["f1"]))
    return {
        "total": len(reruns),
        "workflow_failures": sum(
            row["status"] == "failed" and row["failure_stage"] == "workflow" for row in reruns
        ),
        "missing_usage": sum(not row["usage_complete"] for row in reruns),
        "included": sum(row["included"] for row in reruns),
        "successful_pairs": len(differences),
        "f1_changes": sum(delta != 0 for delta in differences),
        "mean_absolute_f1_change": fmean(differences) if differences else None,
    }


def decision_step(manifest: dict, trajectory: dict, t: int) -> dict:
    """Read one decision from the dataset, keeping its identifiers outside the input."""
    step = trajectory["steps"][t]
    return {
        "trajectory_id": trajectory["trajectory_id"],
        "t": step["t"],
        "input": {
            "system_prompt": manifest["system_prompt"],
            "query": trajectory["query"],
            "state": step["state"],
            "rtg": step["rtg"],
        },
        "target": step["action"],
    }


def _node_evaluation(group: list[dict]) -> dict:
    fields = (
        "execution_id", "kind", "rerun_of", "f1", "em", "input_tokens", "output_tokens",
        "usage_complete", "status", "failure_stage", "failure_reason",
    )
    observations = []
    total_f1 = 0.0
    total_em = total_tokens = n = 0
    for row in group:
        observation = {key: row[key] for key in fields}
        observations.append(observation)
        success = row["status"] == "success"
        workflow_failure = row["status"] == "failed" and row["failure_stage"] == "workflow"
        reason = None
        if not success and not workflow_failure:
            reason = "technical_failure"
        elif not row["usage_complete"]:
            reason = "missing_usage"
        observation["included"] = reason is None
        if reason:
            observation["exclusion_reason"] = reason
            continue

        # Failed workflows count toward n and token cost, adding zero to both scores.
        n += 1
        total_tokens += row["input_tokens"] + row["output_tokens"]
        if success:
            total_f1 += row["f1"]
            total_em += row["em"]
    return {
        "mean_f1": total_f1 / n,
        "mean_em": total_em / n,
        "mean_cost": total_tokens / (1000 * n),
        "n": n,
        "executions": observations,
    }


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def _models(run_dir: Path, config: dict) -> dict:
    roles = ("orchestrator", "executor")
    fields = ("name", "version", "provider", "vllm_version", "reasoning_parser", "decoding")
    if "orchestrator" in config:
        return {
            role: {key: config[role][key] for key in fields if key in config[role]}
            for role in roles
        }

    # Early offline searches recorded the model settings only in the requests.
    models = {}
    for call in _rows(run_dir / "calls.jsonl"):
        role = call["role"]
        if role in models:
            continue
        request = call["request"]
        models[role] = {
            "name": call["model"],
            "version": None,
            "decoding": {k: v for k, v in request.items() if k not in ("model", "messages")},
        }
        if len(models) == len(roles):
            break
    return models


def _manifest(run_dir: Path, run: dict, queries: dict, versions: dict) -> dict:
    config = run["config"]
    code = versions["code"]
    versions.setdefault("operators", {"source": f"{code}/src/workflows/operators.py"})
    versions.setdefault("orchestrator", {
        "source": f"{code}/src/orchestrator/propose.py",
        "prompt": f"{code}/src/orchestrator/prompt.py",
    })
    prompt_path = run_dir / versions["orchestrator"]["prompt"]
    sampling = (
        "dataset", "version", "split", "setting", "level", "eligible_count", "excluded_ids",
        "seed", "rerun_seed", "search_seed", "query_ids", "rerun_ids", "article_order",
    )
    return {
        "source_dir": str(run_dir),
        "task": config["task"],
        "run_id": run["run_id"],
        "round_id": run.get("round_id"),
        "offline": run["offline"],
        "data": {key: queries[key] for key in sampling if key in queries},
        "search": config["search"],
        "models": _models(run_dir, config),
        "versions": versions,
        "system_prompt": run_path(str(prompt_path))["SYSTEM_PROMPT"],
        "extract_command": shlex.join(["python", "tools/extract.py", str(run_dir)]),
        "reward": {
            "aggregation": "equal weight per execution of the same node",
            "kinds": ["initial", "rerun"],
            "rerun_workflow_failure": {"f1": 0, "em": 0, "cost": "actual"},
            "missing_usage": "exclude from both score and cost means",
            "technical_failure": "exclude from both score and cost means",
            "cost_unit": "1000 executor tokens",
            "cost": "(executor_input_tokens + executor_output_tokens) / 1000",
            "edit": [0, 0],
            "stop": ["mean_f1", "-mean_cost"],
            "discount": 1,
        },
    }


def load_search_run(run_dir: str | Path) -> SearchRun:
    """Read one successful search in query order, including unsuccessful roots."""
    run_dir = Path(run_dir)

    def read(name: str) -> dict:
        return json.loads((run_dir / name).read_text(encoding="utf-8"))

    run = read("run.json")
    if "search" not in run["config"]:
        raise ValueError(f"{run_dir}: fixed workflow evaluation, run.json has no search config")
    summary = read("summary.json")
    if summary["status"] != "success":
        reason = summary.get("failure_reason") or "search did not complete"
        raise ValueError(f"{run_dir}: summary.json status={summary['status']}, {reason}")

    queries = read("queries.json")
    query_ids = queries["query_ids"]

    def index(name: str, key: str) -> dict[str, dict]:
        by_query = {qid: {} for qid in query_ids}
        path = run_dir / f"{name}.jsonl"
        for row in _rows(path):
            qid = row["query_id"]
            if qid not in by_query:
                raise ValueError(f"{path}: unknown query {qid} for {key}={row[key]}")
            if row[key] in by_query[qid]:
                if key == "execution_id" and by_query[qid][row[key]] == row:
                    continue
                raise ValueError(f"{path}: {qid} repeated {key}={row[key]}")
            by_query[qid][row[key]] = row
        return by_query

    nodes = index("nodes", "node_id")
    proposals = index("proposals", "proposal_id") if summary["proposal_count"] else {}
    executions = index("executions", "execution_id")
    records = {}
    for qid in query_ids:
        tree = summary["trees"].get(qid)
        expected = tree["node_count"] if tree else 0
        if len(nodes[qid]) != expected:
            missing = tree["nodes"].keys() - nodes[qid].keys() if tree else set()
            children = [n["node_id"] for n in nodes[qid].values() if n["parent_id"] in missing]
            raise ValueError(
                f"{run_dir}: {qid} expected {expected} nodes, got {len(nodes[qid])}, "
                f"missing {sorted(missing)}, affected children {children}"
            )
        records[qid] = QueryRecords(
            query_id=qid,
            query=queries["problems"][qid],
            stop_reason=tree["stop_reason"] if tree else None,
            failure_reason=None if tree else summary["failure_reasons"][qid],
            nodes=nodes[qid],
            proposals=proposals.get(qid, {}),
            executions=executions[qid],
        )

    return SearchRun(_manifest(run_dir, run, queries, read("versions.json")), records)


def extract(run_dir: str | Path) -> Path:
    """Write one offline dataset and return its directory."""
    run = load_search_run(run_dir)
    manifest = run.manifest
    trajectories = list(run.iter_trajectories())
    summary = run.summary(trajectories)

    output = Path("trajectories") / manifest["task"] / manifest["run_id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for name, data in (("manifest.json", manifest), ("summary.json", summary)):
            with (stage / name).open("w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
        with (stage / "trajectories.jsonl").open("w", encoding="utf-8") as file:
            for trajectory in trajectories:
                file.write(json.dumps(trajectory, ensure_ascii=False, allow_nan=False) + "\n")

        if output.exists():
            for path in stage.iterdir():
                path.replace(output / path.name)
        else:
            stage.rename(output)
    return output
