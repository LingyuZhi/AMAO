# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 11:11
# @Author  : lingyu
# @Desc    : Replay workflow search decisions and costs from a saved run.

import argparse
import json
import sys
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path
from statistics import median


def _rows(folder: Path, name: str):
    path = folder / f"{name}.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def _check(actual, expected, label: str) -> None:
    if actual != expected:
        raise ValueError(f"Replay mismatch in {label}: {actual!r} != {expected!r}")


def _index(folder: Path, name: str, key: str) -> dict:
    rows = {}
    for row in _rows(folder, name):
        if row[key] in rows:
            raise ValueError(f"Repeated {key}: {row[key]}")
        rows[row[key]] = row
    return rows


def _account(calls, executions, proposals, summary):
    from src.records import _summarize_usage

    # Use the provider's original counts. Completion tokens include reasoning.
    tokens = {}
    for cid, call in calls.items():
        response = call["response"]
        usage = (response.get("usage") or {}) if isinstance(response, dict) else {}
        pair = usage.get("prompt_tokens"), usage.get("completion_tokens")
        _check(pair, (call["input_tokens"], call["output_tokens"]), cid)
        _check(None not in pair, call["usage_complete"], cid)
        tokens[cid] = pair

    groups = {"orchestrator": [], "initial": [], "rerun": []}
    for eid, execution in executions.items():
        owned = {}
        for cid in execution["call_ids"]:
            call = calls[cid]
            _check(call["role"], "executor", cid)
            _check(call["execution_id"], eid, cid)
            for key in ("query_id", "node_id"):
                _check(call[key], execution[key], cid)
            owned[cid] = tokens[cid]
            groups[execution["kind"]].append(cid)
        totals = _summarize_usage(owned)
        for key in ("input_tokens", "output_tokens"):
            _check(totals[f"known_{key}"], execution[key], eid)
        _check(totals["total_cost"], execution["cost"], eid)
        _check(not totals["missing_usage_call_ids"], execution["usage_complete"], eid)

    excluded = []
    for proposal in proposals:
        cid = proposal["call_id"]
        call = calls[cid]
        _check(call["role"], "orchestrator", cid)
        for key in ("query_id", "proposal_id"):
            _check(call[key], proposal[key], cid)
        groups["orchestrator"].append(cid)
        if proposal["execution_id"] and proposal["outcome"] != "added":
            excluded.append(proposal["execution_id"])

    owners = Counter(cid for ids in groups.values() for cid in ids)
    _check(owners, Counter(calls.keys()), "call ownership")

    def usage(ids):
        # The log orders missing calls by completion, even across parallel branches.
        selected = set(ids)
        return _summarize_usage({k: v for k, v in tokens.items() if k in selected})

    for kind, ids in groups.items():
        totals = usage(ids)
        _check(totals, summary["usage"][kind], kind)
        print(kind, len(ids), "calls,", totals["known_total_tokens"], "known tokens,",
              len(totals["missing_usage_call_ids"]), "incomplete")
    extra = summary["unadmitted_candidates"]
    _check(sorted(excluded), extra["execution_ids"], "unadmitted candidates")
    subset = usage(cid for eid in excluded for cid in executions[eid]["call_ids"])
    _check(subset, extra["usage"], "unadmitted usage")


def _load_candidate(proposal, call, parent, versions):
    from src.orchestrator.propose import parse_action
    from src.workflows.versions import VersionRejected

    pid = proposal["proposal_id"]
    if call["status"] != "success":
        outcome = "cancelled" if call["status"] == "cancelled" else "interrupted"
        _check(outcome, proposal["outcome"], pid)
        return None
    choice = call["response"]["choices"][0]
    truncated = choice.get("finish_reason") == "length"
    action = None if truncated else parse_action(choice["message"].get("content") or "")
    _check(action, proposal["action"], pid)
    if action is None:
        _check(proposal["outcome"], "rejected", pid)
        _check(proposal["rejection_reason"], "truncated" if truncated else "invalid_format", pid)
        return None
    if action == "STOP":
        _check(proposal["outcome"], "stop", pid)
        return None
    try:
        # Include failed executions in same-parent duplicate detection.
        return versions.apply(parent, action, node_id=proposal["candidate_id"])
    except VersionRejected as error:
        _check(proposal["outcome"], "rejected", pid)
        _check(error.reason, proposal["rejection_reason"], pid)
        return None


def _insert(tree, parents, row, candidate, execution):
    """Backpropagate the endpoint along the stored parent links, independently of the path."""
    from src.search import SearchEdge, SearchNode

    key = candidate.node_id
    parents[key] = row["parent_id"]
    parent = tree.nodes[parents[key]]
    tree.nodes[key] = SearchNode(candidate, execution, depth=parent.depth + 1)
    parent.children[key] = SearchEdge()
    while key in parents:
        ancestor = tree.nodes[parents[key]]
        ancestor.visits += 1
        edge = ancestor.children[key]
        edge.visits += 1
        edge.sum_y += execution["f1"]
        edge.sum_c += execution["cost"]
        key = parents[key]


def _replay_tree(tree, nodes, proposals, calls, executions, saved):
    from src.workflows.versions import WorkflowVersions

    qid = tree.query_id
    versions = WorkflowVersions()
    parents = {}
    rows = iter(nodes)
    root = next(rows)
    _check(root["node_id"], tree.root.version.node_id, qid)
    _check((root["parent_id"], root["proposal_id"]), (None, None), qid)
    _check(root["execution_id"], tree.root.execution["execution_id"], qid)
    for proposal in proposals:
        pid = proposal["proposal_id"]
        decision = tree.begin_proposal()
        if decision is None:
            raise ValueError(f"Unexpected proposal after termination: {pid}")
        for key, value in decision.items():
            _check(list(value) if isinstance(value, tuple) else value, proposal[key], f"{pid} {key}")

        parent_id = decision["parent_id"]
        parent = tree.nodes[parent_id]
        candidate = _load_candidate(proposal, calls[proposal["call_id"]], parent.version, versions)
        eid = proposal["execution_id"]
        if proposal["outcome"] in ("interrupted", "cancelled"):
            tree.interruption = proposal["outcome"]
        if candidate is None:
            _check(eid, None, pid)
        else:
            execution = executions[eid]
            _check(execution["kind"], "initial", pid)
            _check((execution["query_id"], execution["node_id"]), (qid, candidate.node_id), pid)
            valid = (
                execution["status"] == "success"
                and execution["f1"] is not None
                and execution["usage_complete"]
            )
            _check(valid, proposal["outcome"] == "added", pid)
            if valid:
                row = next(rows, None)
                if row is None:
                    raise ValueError(f"Missing node for {pid}")
                key = candidate.node_id
                _check((row["node_id"], row["parent_id"]), (key, parent_id), pid)
                _check((row["proposal_id"], row["execution_id"]), (pid, eid), pid)
                if key in tree.nodes:
                    raise ValueError(f"Repeated node {qid} {key}")
                _insert(tree, parents, row, candidate, execution)
        _check(tree.stop_reason, proposal["stop_reason"], f"{pid} stop reason")

    _check(len(nodes), len(tree.nodes), f"{qid} nodes")
    _check(tree.root.visits, len(nodes), f"{qid} root visits")
    for row in nodes:
        key = row["node_id"]
        node = tree.nodes[key]
        for field in ("workflow", "prompt"):
            _check(getattr(node.version, field), row[field], f"{qid} {key} {field}")
        _check(node.depth, row["depth"], f"{qid} {key} depth")
        for child_id, edge in node.children.items():
            _check(edge.visits, tree.nodes[child_id].visits, f"{qid} {key} -> {child_id}")
    for key, value in tree.statistics().items():
        _check(value, saved[key], f"{qid} {key}")


def replay(folder: Path) -> None:
    def read(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))

    versions = read("versions")
    # Load the template, parser and selection policy saved with the run.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(folder / versions["code"]))
    from src.search import SearchConfig, SearchNode, SearchTree, WorkflowVersion

    source = Path(versions["workflow"]["source"]).relative_to(versions["code"])
    module = import_module(".".join(source.with_suffix("").parts))
    root = WorkflowVersion(versions["workflow"]["node_id"], module.Workflow)
    options = read("run")["config"]["search"]
    options.pop("max_calls_per_workflow")
    config = SearchConfig(**options)
    queries, summary = read("queries"), read("summary")
    calls = _index(folder, "calls", "call_id")
    executions = _index(folder, "executions", "execution_id")
    proposals = list(_rows(folder, "proposals"))
    _account(calls, executions, proposals, summary)

    nodes = defaultdict(list)
    by_query = defaultdict(list)
    for row in _rows(folder, "nodes"):
        nodes[row["query_id"]].append(row)
    for proposal in proposals:
        by_query[proposal["query_id"]].append(proposal)
    _check(set(nodes), set(summary["trees"]), "tree IDs")
    _check(sum(map(len, nodes.values())), summary["node_count"], "node count")
    _check(len(proposals), summary["proposal_count"], "proposal count")
    _check(Counter(p["outcome"] for p in proposals), summary["proposal_outcomes"], "outcomes")
    _check(len(executions), summary["execution_count"], "execution count")
    roots = {qid: executions[queries["roots"][qid]["execution_id"]] for qid in nodes}
    output_median = median(e["output_tokens"] for e in roots.values()) if roots else None
    _check(output_median, summary["O_med"], "root output median")
    for qid, execution in roots.items():
        _check((execution["query_id"], execution["node_id"]), (qid, root.node_id), qid)
        _check((execution["kind"], execution["status"]), ("initial", "success"), qid)
        baseline = (execution["input_tokens"] + output_median) / 1000
        _check(baseline, queries["roots"][qid]["B_i"], f"{qid} baseline")
        tree = SearchTree(qid, queries["problems"][qid], baseline, SearchNode(root, execution), config)
        _replay_tree(tree, nodes[qid], by_query[qid], calls, executions, summary["trees"][qid])
        print(qid, len(tree.nodes), "nodes,", tree.proposals, "proposals,", tree.stop_reason)

    initial = [e["execution_id"] for e in executions.values() if e["kind"] == "initial"]
    owners = [r["execution_id"] for r in queries.get("roots", {}).values()]
    owners.extend(p["execution_id"] for p in proposals if p["execution_id"])
    _check(Counter(initial), Counter(owners), "initial executions")
    targets = {
        n["execution_id"] for qid in queries["rerun_ids"] for n in nodes[qid]
    }
    repeated = set()
    for ex in executions.values():
        if ex["kind"] == "rerun":
            eid = ex["rerun_of"]
            if eid not in targets or eid in repeated:
                raise ValueError(f"Unexpected rerun of {eid}")
            repeated.add(eid)
            for key in ("query_id", "node_id"):
                _check(ex[key], executions[eid][key], eid)
    if summary["status"] == "success":
        _check(repeated, targets, "diagnostic reruns")
    _check(len(initial), summary["initial_count"], "initial count")
    _check(len(repeated), summary["rerun_count"], "rerun count")
    print(f"Replay OK for {summary['status']} run: {len(proposals)} proposals, "
          f"{len(initial)} initial, {len(repeated)} reruns, {len(calls)} calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay a saved search without model calls.")
    parser.add_argument("run_dir", type=Path)
    replay(parser.parse_args().run_dir.resolve())
