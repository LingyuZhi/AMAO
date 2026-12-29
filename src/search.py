# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 10:40
# @Author  : lingyu
# @Desc    : HotpotQA root evaluation and per-query workflow search.

import asyncio
import inspect
import json
import math
import random
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import median

from benchmarks.benchmark import run_queries
from benchmarks.hotpotqa import HotpotQABenchmark
from .evaluation import Evaluator
from .orchestrator.propose import Orchestrator
from .workflows.versions import VersionRejected, WorkflowVersion, WorkflowVersions


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 42
    max_nodes: int = 9
    max_depth: int = 3
    max_children: int = 3
    max_proposals: int = 18
    max_proposals_per_node: int = 6
    lambda_values: tuple[float, ...] = (0.0, 0.05, 0.10)
    beta: float = 0.2
    cost_multipliers: tuple[int, ...] = (1, 2, 4)
    quality_target: float = 1.0


@dataclass
class SearchEdge:
    visits: int = 0
    sum_y: float = 0.0
    sum_c: float = 0.0

    def scores(self, parent_visits: int, lambda_search: float, beta: float) -> dict:
        """Capture this edge's statistics before the next backpropagation."""
        q = self.sum_y / self.visits - lambda_search * (self.sum_c / self.visits)
        bonus = beta * math.sqrt(math.log1p(parent_visits) / (1 + self.visits))
        return {
            "visits": self.visits,
            "sum_y": self.sum_y,
            "sum_c": self.sum_c,
            "Q": q,
            "S": q + bonus,
        }


@dataclass
class SearchNode:
    version: WorkflowVersion
    execution: dict
    depth: int = 0
    visits: int = 1
    proposals: int = 0
    children: dict[str, SearchEdge] = field(default_factory=dict)
    modification: str = ""


@dataclass
class SearchTree:
    query_id: str
    problem: str
    baseline: float
    root: SearchNode
    config: SearchConfig = field(default_factory=SearchConfig)
    nodes: dict[str, SearchNode] = field(init=False)
    proposals: int = field(default=0, init=False)
    interruption: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.nodes = {self.root.version.node_id: self.root}
        seed = f"{self.config.seed}:{self.query_id}"
        self._lambda_rng = random.Random(f"{seed}:lambda")
        self._target_rng = random.Random(f"{seed}:target")
        self._tie_rng = random.Random(f"{seed}:tie")
        self._order = ()

    def _can_expand(self, node: SearchNode) -> bool:
        return (
            node.depth < self.config.max_depth
            and len(node.children) < self.config.max_children
            and node.proposals < self.config.max_proposals_per_node
        )

    def _has_room(self, node: SearchNode) -> bool:
        return self._can_expand(node) or any(
            self._has_room(self.nodes[child_id]) for child_id in node.children
        )

    @property
    def stop_reason(self) -> str | None:
        if self.interruption is not None:
            return self.interruption
        if len(self.nodes) >= self.config.max_nodes:
            return "max_nodes"
        if self.proposals >= self.config.max_proposals:
            return "max_proposals"
        if not self._has_room(self.root):
            return "no_expandable_nodes"
        return None

    def statistics(self) -> dict:
        return {
            "stop_reason": self.stop_reason or "not_started",
            "node_count": len(self.nodes),
            "proposal_count": self.proposals,
            "nodes": {
                node_id: {
                    "depth": node.depth,
                    "visits": node.visits,
                    "proposals": node.proposals,
                    "children": {key: asdict(edge) for key, edge in node.children.items()},
                }
                for node_id, node in self.nodes.items()
            },
        }

    def select_parent(self, lambda_search: float) -> tuple[list[str], list[dict]]:
        """Descend with one cost weight, without consuming a proposal or target."""
        node = self.root
        path = [node.version.node_id]
        steps = []
        while not self._can_expand(node):
            candidates = {
                child_id: edge.scores(node.visits, lambda_search, self.config.beta)
                for child_id, edge in node.children.items()
                if self._has_room(self.nodes[child_id])
            }
            if not candidates:
                raise ValueError("No expandable nodes")
            best = max(item["S"] for item in candidates.values())
            tied = [key for key, item in candidates.items() if item["S"] == best]
            selected = tied[0] if len(tied) == 1 else self._tie_rng.choice(tied)
            steps.append({
                "parent_id": path[-1],
                "parent_visits": node.visits,
                "candidates": candidates,
                "selected": selected,
            })
            path.append(selected)
            node = self.nodes[selected]
        return path, steps

    def begin_proposal(self) -> dict | None:
        """Reserve both proposal slots and the next target just before sending."""
        if self.stop_reason is not None:
            return None

        lambda_search = self._lambda_rng.choice(self.config.lambda_values)
        path, steps = self.select_parent(lambda_search)
        parent = self.nodes[path[-1]]
        multipliers = self.config.cost_multipliers
        index = self.proposals % len(multipliers)
        if index == 0:
            self._order = tuple(self._target_rng.sample(multipliers, len(multipliers)))
        k = self._order[index]
        self.proposals += 1
        parent.proposals += 1
        return {
            "tree_id": self.query_id,
            "query_id": self.query_id,
            "proposal_id": f"{self.query_id}:P{self.proposals}",
            "proposal_number": self.proposals,
            "parent_id": path[-1],
            "parent_proposal_number": parent.proposals,
            "path": path,
            "selection": steps,
            "lambda_search": lambda_search,
            "B_i": self.baseline,
            "multiplier_order": self._order,
            "multiplier_index": index,
            "multiplier": k,
            "requested_rtg": (self.config.quality_target, -k * self.baseline),
        }

    def add_child(
        self, proposal: dict, version: WorkflowVersion, execution: dict
    ) -> SearchNode | None:
        """Attach a valid endpoint and backpropagate its own score and cost once."""
        reason = _evaluation_failure(execution)
        if reason is not None:
            proposal["failure_reason"] = reason
            return None
        node_id = version.node_id
        if node_id in self.nodes:
            raise ValueError(f"Node {node_id} already exists")
        parent = self.nodes[proposal["parent_id"]]
        child = SearchNode(version, execution, depth=parent.depth + 1)
        self.nodes[node_id] = child
        parent.children[node_id] = SearchEdge()

        # The new node starts at one visit. Only ancestors need their visits raised.
        for source_id, target_id in pairwise([*proposal["path"], node_id]):
            source = self.nodes[source_id]
            source.visits += 1
            edge = source.children[target_id]
            edge.visits += 1
            edge.sum_y += execution["f1"]
            edge.sum_c += execution["cost"]
        return child


def sample_queries(
    benchmark: HotpotQABenchmark,
    *,
    seed: int,
    rerun_seed: int,
    count: int = 32,
    rerun_count: int = 8,
    acceptance_path: str | Path = "data/hotpotqa_acceptance.json",
) -> dict:
    """Select both ordered samples before any root results are available."""
    acceptance = json.loads(Path(acceptance_path).read_text(encoding="utf-8"))
    excluded = acceptance["query_ids"]
    query_ids = benchmark.sample_ids(count, seed, exclude_ids=excluded)
    rerun_ids = random.Random(rerun_seed).sample(query_ids, rerun_count)
    return {
        "dataset": acceptance["dataset"],
        "version": acceptance["version"],
        "split": acceptance["split"],
        "setting": acceptance["setting"],
        "seed": seed,
        "rerun_seed": rerun_seed,
        "excluded_ids": excluded,
        "query_ids": query_ids,
        "rerun_ids": rerun_ids,
        "article_order": {qid: benchmark.article_titles(qid) for qid in query_ids},
    }


def _evaluation_failure(execution: dict) -> str | None:
    if execution["status"] != "success":
        return execution["failure_reason"] or execution["status"]
    if not execution["usage_complete"] or execution["cost"] is None:
        return "missing_usage"
    if execution["f1"] is None:
        return "missing_score"
    return None


def _root_result(execution: dict) -> dict:
    return {
        "execution_id": execution["execution_id"],
        "input_tokens": execution["input_tokens"],
        "output_tokens": execution["output_tokens"],
        "usage_complete": execution["usage_complete"],
        "failure_reason": _evaluation_failure(execution),
        "B_i": None,
    }


async def evaluate_roots(
    evaluator: Evaluator,
    version: WorkflowVersion,
    manifest: dict,
    *,
    concurrency: int = 4,
    config: SearchConfig = SearchConfig(),
) -> dict[str, SearchTree]:
    """Evaluate W0 once per query and initialize trees in the sampled order."""
    manifest = {**manifest, "search_seed": config.seed}
    query_ids = manifest["query_ids"]
    benchmark = evaluator.benchmark
    records = evaluator.records
    problems = {qid: benchmark.build_problem(qid) for qid in query_ids}
    input_rule = inspect.getsource(benchmark.build_problem)
    records.write_queries(manifest, problems, input_rule)

    executions = {}

    async def evaluate_one(query_id: str) -> None:
        executions[query_id] = await evaluator.evaluate(query_id, version)

    try:
        await run_queries(query_ids, evaluate_one, concurrency=concurrency)
    except (Exception, asyncio.CancelledError):
        # A partial batch has per-query usage but no shared median or baselines.
        for execution in records.interrupted_executions:
            executions[execution["query_id"]] = execution
        partial = {
            qid: _root_result(executions[qid]) for qid in query_ids if qid in executions
        }
        records.write_queries({**manifest, "roots": partial}, problems, input_rule)
        raise

    roots = {qid: _root_result(executions[qid]) for qid in query_ids}
    valid = [qid for qid in query_ids if roots[qid]["failure_reason"] is None]
    output_median = median(roots[qid]["output_tokens"] for qid in valid) if valid else None
    trees = {}
    for qid in valid:
        baseline = (roots[qid]["input_tokens"] + output_median) / 1000
        roots[qid]["B_i"] = baseline
        trees[qid] = SearchTree(
            query_id=qid,
            problem=problems[qid],
            baseline=baseline,
            root=SearchNode(version, executions[qid]),
            config=config,
        )
        records.write_node(qid, trees[qid].root)

    stats = {
        "valid_root_count": len(valid),
        "O_med": output_median,
        "missing_usage_ids": [qid for qid in query_ids if not roots[qid]["usage_complete"]],
    }
    records.write_queries({**manifest, **stats, "roots": roots}, problems, input_rule)
    return trees


async def _run_proposal(
    tree: SearchTree,
    proposal: dict,
    versions: WorkflowVersions,
    orchestrator: Orchestrator,
    evaluator: Evaluator,
) -> str:
    parent = tree.nodes[proposal["parent_id"]]
    history = [tree.nodes[node_id].modification for node_id in proposal["path"][1:]]
    result = await orchestrator.propose(
        proposal_id=proposal["proposal_id"],
        query_id=tree.query_id,
        query=tree.problem,
        workflow=parent.version.workflow,
        prompt=parent.version.prompt,
        history=history,
        requested_rtg=proposal["requested_rtg"],
    )
    proposal.update(result)
    action = result["action"]
    if action == "STOP":
        return "stop"
    if action is None:
        return "rejected"

    # Failed executions also keep a distinct version ID in the call log.
    candidate_id = f"W{proposal['proposal_number']}"
    try:
        version = versions.apply(parent.version, action, node_id=candidate_id)
    except VersionRejected as error:
        proposal["rejection_reason"] = error.reason
        proposal["failure_reason"] = str(error)
        return "rejected"

    proposal["candidate_id"] = candidate_id
    execution = await evaluator.evaluate(tree.query_id, version)
    proposal["execution_id"] = execution["execution_id"]
    child = tree.add_child(proposal, version, execution)
    if child is None:
        if execution["status"] == "success":
            return proposal["failure_reason"]
        return "execution_failed"

    child.modification = action["modification"]
    evaluator.records.write_node(
        tree.query_id,
        child,
        parent_id=proposal["parent_id"],
        proposal_id=proposal["proposal_id"],
    )
    return "added"


async def search_query(
    tree: SearchTree, orchestrator: Orchestrator, evaluator: Evaluator
) -> SearchTree:
    """Search one initialized tree, saving each traversal before selecting again."""
    versions = WorkflowVersions()
    while (proposal := tree.begin_proposal()) is not None:
        proposal.update(
            call_id=None,
            action=None,
            rejection_reason=None,
            candidate_id=None,
            execution_id=None,
            failure_reason=None,
        )
        try:
            proposal["outcome"] = await _run_proposal(
                tree, proposal, versions, orchestrator, evaluator
            )
        except (Exception, asyncio.CancelledError) as error:
            tree.interruption = (
                "cancelled" if isinstance(error, asyncio.CancelledError) else "interrupted"
            )
            proposal["outcome"] = tree.interruption
            proposal["failure_reason"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            proposal["stop_reason"] = tree.stop_reason
            evaluator.records.write_proposal(proposal)
    return tree


async def search_batch(
    orchestrator: Orchestrator,
    evaluator: Evaluator,
    version: WorkflowVersion,
    manifest: dict,
    *,
    concurrency: int = 4,
    config: SearchConfig = SearchConfig(),
) -> dict:
    """Finish all roots, then all searches, before rerunning selected versions."""
    trees = {}
    status = "success"
    failure_reason = None
    stage = "configuration"

    async def search_one(query_id: str) -> None:
        await search_query(trees[query_id], orchestrator, evaluator)

    async def rerun_one(query_id: str) -> None:
        for node in trees[query_id].nodes.values():
            await evaluator.evaluate(
                query_id, node.version, rerun_of=node.execution["execution_id"]
            )

    try:
        if not config.lambda_values or not config.cost_multipliers:
            raise ValueError("Search requires lambda values and cost multipliers")
        if orchestrator.records is not evaluator.records:
            raise ValueError("Both clients must use the same run records")
        stage = "roots"
        trees = await evaluate_roots(
            evaluator, version, manifest, concurrency=concurrency, config=config
        )
        if trees:
            stage = "search"
            await run_queries(list(trees), search_one, concurrency=concurrency)
            stage = "reruns"
            rerun_ids = [qid for qid in manifest["rerun_ids"] if qid in trees]
            await run_queries(rerun_ids, rerun_one, concurrency=concurrency)
        else:
            status = "no_valid_roots"
    except (Exception, asyncio.CancelledError) as error:
        status = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        failure_reason = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary = evaluator.records.search_summary(
            manifest, {qid: tree.statistics() for qid, tree in trees.items()}
        )
        summary.update(
            status=status,
            failure_stage=stage if failure_reason else None,
            failure_reason=failure_reason,
        )
        evaluator.records.write_summary(summary)
    return summary
