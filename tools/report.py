# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 11:19
# @Author  : lingyu
# @Desc    : Compare HotpotQA workflow versions and diagnostic reruns from saved records.

import argparse
import json
from collections import Counter, defaultdict
from difflib import unified_diff
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import fmean


_STOP_REASONS = {
    "max_nodes": "Node limit reached",
    "max_proposals": "Proposal limit reached",
    "no_expandable_nodes": "No expandable nodes",
    "missing_usage": "Missing root token counts",
    "missing_score": "Missing root score",
    "interrupted": "Interrupted",
    "cancelled": "Cancelled",
    "not_started": "Not started",
}


def _rows(folder: Path, name: str):
    path = folder / f"{name}.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def _delta(current, reference):
    if not current or not reference:
        return None
    return {
        key: current[key] - reference[key] if current[key] is not None else None
        for key in ("f1", "em", "cost")
    }


def _stability(versions):
    pairs = [
        (v["initial"]["f1"], v["rerun"]["f1"]) for v in versions
        if v["rerun"] and v["rerun"]["status"] == "success" and v["rerun"]["f1"] is not None
    ]
    gaps = []
    order = Counter()
    for (first, repeat), (other, repeated_other) in combinations(pairs, 2):
        before, after = first - other, repeat - repeated_other
        gaps.append(abs(before))
        if before == after == 0:
            order["tied_both"] += 1
        elif before == 0 or after == 0:
            order["tied_once"] += 1
        else:
            order["preserved" if before * after > 0 else "reversed"] += 1
    return {
        "scored_reruns": len(pairs),
        "within_version": fmean(abs(a - b) for a, b in pairs) if pairs else None,
        "between_versions": fmean(gaps) if gaps else None,
        "order": order,
    }


def _compare(versions):
    # All comparisons to the root and parent use first evaluations only.
    changes = [v["vs_root"] for v in versions if v["parent_id"] is not None]
    improved = sum(d["f1"] > 0 for d in changes)
    cheaper = sum(d["f1"] >= 0 and d["cost"] < 0 for d in changes)
    return {
        "node_count": len(versions),
        "max_depth": max((v["depth"] for v in versions), default=None),
        "compared": len(changes),
        "improved": improved,
        "cheaper": cheaper,
        "improved_rate": improved / len(changes) if changes else None,
        "cheaper_rate": cheaper / len(changes) if changes else None,
        **_stability(versions),
    }


def _versions(folder, executions, proposals):
    reruns = {e["rerun_of"]: e for e in executions.values() if e["kind"] == "rerun"}
    versions = defaultdict(list)
    first = {}
    for node in _rows(folder, "nodes"):
        qid, parent = node["query_id"], node["parent_id"]
        initial = executions[node["execution_id"]]
        repeat = reruns.get(node["execution_id"])
        action = proposals[node["proposal_id"]]["action"] if parent else None
        first[qid, node["node_id"]] = initial
        versions[qid].append({
            **node,
            "modification": action["modification"] if action else None,
            "initial": initial,
            "rerun": repeat,
            "vs_parent": _delta(initial, first[qid, parent]) if parent else None,
            "vs_root": _delta(initial, versions[qid][0]["initial"]) if parent else None,
            "rerun_delta": _delta(repeat, initial),
        })
    return versions


def _analyze(folder, manifest, summary, capacity):
    executions = {e["execution_id"]: e for e in _rows(folder, "executions")}
    proposals = {p["proposal_id"]: p for p in _rows(folder, "proposals")}
    versions = _versions(folder, executions, proposals)
    usage = defaultdict(lambda: {"calls": 0, "missing_usage": 0, "known_tokens": None})
    models = defaultdict(Counter)
    for call in _rows(folder, "calls"):
        if call["status"] == "success":
            models[call["role"]][call["response"]["model"]] += 1
        counts = usage[call["query_id"]]
        counts["calls"] += 1
        counts["missing_usage"] += not call["usage_complete"]
        for n in (call["input_tokens"], call["output_tokens"]):
            if n is not None:
                counts["known_tokens"] = (counts["known_tokens"] or 0) + n

    by_query = {}
    for qid in manifest["query_ids"]:
        tree = summary["trees"].get(qid)
        root = manifest["roots"].get(qid)
        selected = qid in manifest["rerun_ids"]
        items = versions[qid]
        repeats = [v["rerun"] for v in items if v["rerun"]]
        local = [p for p in proposals.values() if p["query_id"] == qid]
        excluded = [
            {"proposal_id": p["proposal_id"], "parent_id": p["parent_id"],
             "reason": p["failure_reason"], "execution": executions[p["execution_id"]]}
            for p in local if p["execution_id"] and p["outcome"] != "added"
        ]
        reason = (root["failure_reason"] or "interrupted") if root else "not_started"
        by_query[qid] = {
            "stop_reason": tree["stop_reason"] if tree else reason,
            "root": executions[root["execution_id"]] if root else None,
            "proposal_outcomes": Counter(p["rejection_reason"] or p["outcome"] for p in local),
            "unadmitted": excluded,
            "usage": usage[qid],
            "node_gap": capacity - len(items),
            "rerun_selected": selected,
            "planned_reruns": len(items) if selected else 0,
            "rerun_count": len(repeats),
            "rerun_gap": capacity - len(repeats) if selected else 0,
            "rerun_failures": sum(e["status"] != "success" for e in repeats),
            "rerun_missing_usage": sum(not e["usage_complete"] for e in repeats),
            **_compare(items),
        }
    return by_query, versions, models


def _aggregate(queries):
    comparisons = [q for q in queries if q["compared"]]
    matched = [q for q in queries if q["between_versions"] is not None]
    order = Counter()
    for q in matched:
        order.update(q["order"])
    return {
        "node_gap": sum(q["node_gap"] for q in queries),
        "rerun_gap": sum(q["rerun_gap"] for q in queries),
        "scored_reruns": sum(q["scored_reruns"] for q in queries),
        "comparison_queries": len(comparisons),
        "versions_compared": sum(q["compared"] for q in comparisons),
        "improved_rate": fmean(q["improved_rate"] for q in comparisons) if comparisons else None,
        "cheaper_rate": fmean(q["cheaper_rate"] for q in comparisons) if comparisons else None,
        "matched_queries": len(matched),
        "matched_versions": sum(q["scored_reruns"] for q in matched),
        "within_version": fmean(q["within_version"] for q in matched) if matched else None,
        "between_versions": fmean(q["between_versions"] for q in matched) if matched else None,
        "order": order,
    }


def _show(value, fmt=""):
    return format(value, fmt) if value is not None else "—"


def _metrics(row, *, delta=False):
    if not row:
        return "—"
    sign = "+" if delta else ""
    return " / ".join(
        _show(row[key], sign + fmt)
        for key, fmt in (("f1", ".4f"), ("em", ".0f"), ("cost", ".3f"))
    )


def _version_markdown(manifest, versions):
    lines = [
        "# HotpotQA workflow versions by question",
        "",
        "[Summary](report.md) · [Predictions and execution records](versions.jsonl)",
        "",
        "Each result shows **F1 / exact match (EM) / cost in thousands of tokens**. "
        "The parent comparison subtracts the parent's initial result from the child's. "
        "The rerun comparison subtracts the initial result from the rerun of the same version. "
        "A dash indicates an unavailable value. Expand an edit to see the code and prompt changes.",
        "",
    ]
    root = next((items[0] for items in versions.values() if items), None)
    if root:
        lines += [
            "## Shared root workflow (W0)", "", "```python", root["workflow"], "", root["prompt"], "```", "",
        ]
    for qid in manifest["query_ids"]:
        question = manifest["problems"][qid].partition("\n\nContext:\n")[0].removeprefix("Question: ")
        lines += [f"## {qid}", "", escape(question, quote=False), ""]
        nodes = {v["node_id"]: v for v in versions[qid]}
        if not nodes:
            lines += ["No valid versions.", ""]
            continue
        lines += [
            "| Version | Parent | Initial | Change from parent | Rerun | Change from initial |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for node_id, v in nodes.items():
            lines.append(
                f"| {node_id} | {_show(v['parent_id'])} | {_metrics(v['initial'])} | "
                f"{_metrics(v['vs_parent'], delta=True)} | {_metrics(v['rerun'])} | "
                f"{_metrics(v['rerun_delta'], delta=True)} |"
            )
        lines.append("")
        for node_id, v in nodes.items():
            parent_id = v["parent_id"]
            if parent_id is None:
                continue
            lines += [
                f"<details><summary>{parent_id} → {node_id} · {escape(v['modification'])}</summary>",
                "", "```diff",
            ]
            for name in ("workflow", "prompt"):
                lines.extend(unified_diff(
                    nodes[parent_id][name].splitlines(), v[name].splitlines(),
                    fromfile=f"{parent_id}/{name}.py", tofile=f"{node_id}/{name}.py",
                    lineterm="",
                ))
            lines += ["```", "", "</details>", ""]
    return "\n".join(lines)


def _markdown(run, summary, by_query, totals, capacity, models):
    queries = by_query.values()
    mode = "offline responses" if run["offline"] else "live models"
    selected = sum(q["rerun_selected"] for q in queries)
    actual = summary["rerun_count"]
    missing = selected * capacity - summary["planned_reruns"]
    pending = summary["planned_reruns"] - actual
    excluded = summary["unadmitted_candidates"]
    order = totals["order"]
    strict = order["preserved"] + order["reversed"]
    outcomes = ", ".join(f"{n} `{key}`" for key, n in summary["proposal_outcomes"].items())
    breakdown = f" ({outcomes})" if outcomes else ""
    lines = [
        f"# HotpotQA workflow comparison ({mode})",
        "",
        f"Run `{run['run_id']}` · Status `{summary['status']}`",
        "",
        "## Comparison with the root workflow",
        "",
        "For each question, we compare each valid non-root version with the root on its "
        "first execution. We average the resulting rates across questions with at least "
        "one valid non-root version, giving each question equal weight.",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Questions with a valid root / total | {summary['valid_root_count']} / {len(queries)} |",
        f"| Questions with a valid non-root version | {totals['comparison_queries']} |",
        f"| Non-root versions compared | {totals['versions_compared']} |",
        f"| Higher F1 than the root | **{_show(totals['improved_rate'], '.2%')}** |",
        f"| Lower cost without F1 loss | **{_show(totals['cheaper_rate'], '.2%')}** |",
        "",
        "## Rerun stability",
        "",
        "The stability comparison includes only questions with at least two versions "
        "that received F1 scores on both runs. Each question has equal weight.",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Questions selected for reruns | {selected} |",
        f"| Reruns with an F1 score | {totals['scored_reruns']} |",
        f"| Questions included in the comparison | {totals['matched_queries']} |",
        f"| Versions included in the comparison | {totals['matched_versions']} |",
        f"| Mean absolute F1 difference between runs of the same version | "
        f"{_show(totals['within_version'], '.4f')} |",
        f"| Mean absolute F1 difference between versions on the initial run | "
        f"{_show(totals['between_versions'], '.4f')} |",
        "",
        f"Of the {strict} version pairs with distinct F1 scores on both runs, "
        f"{order['preserved']} kept the same ranking and {order['reversed']} reversed it. "
        f"Another {order['tied_once']} tied on one run and {order['tied_both']} tied on both.",
        "",
        "## Search coverage and token usage",
        "",
        "| Measure | Count |",
        "|---|---:|",
        f"| Proposals | {summary['proposal_count']}{breakdown} |",
        f"| Valid nodes / maximum | {summary['node_count']} / {len(queries) * capacity} |",
        f"| Unfilled node slots | {totals['node_gap']} |",
        f"| Initial executions | {summary['initial_count']} |",
        f"| Executed candidates excluded from the tree | {excluded['count']} |",
        f"| Rerun attempts / maximum | {actual} / {selected * capacity} |",
        f"| Reruns unavailable due to unfilled node slots | {missing} |",
        f"| Existing versions awaiting a rerun | {pending} |",
        f"| Failed or cancelled reruns | {sum(q['rerun_failures'] for q in queries)} |",
        f"| Reruns with incomplete token counts | {sum(q['rerun_missing_usage'] for q in queries)} |",
        "",
        "| Stage | Calls | Known input tokens | Known output tokens | "
        "Calls with incomplete usage | Total cost (thousands of tokens) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    usage = summary["usage"]
    for label, row in [
        ("Orchestration", usage["orchestrator"]), ("Initial executions", usage["initial"]),
        ("Excluded candidates (included above)", excluded["usage"]), ("Reruns", usage["rerun"]),
    ]:
        lines.append(
            f"| {label} | {row['call_count']} | {_show(row['known_input_tokens'])} | "
            f"{_show(row['known_output_tokens'])} | {len(row['missing_usage_call_ids'])} | "
            f"{_show(row['total_cost'], '.3f')} |"
        )
    lines += [
        "",
        "## Model identifiers",
        "",
        "| Role | Configured version | Requested model | Returned model and successful calls |",
        "|---|---|---|---|",
    ]
    for role, label in (("orchestrator", "Orchestrator"), ("executor", "Executor")):
        spec = run["config"][role]
        received = ", ".join(f"`{model}` × {n}" for model, n in models[role].items())
        lines.append(f"| {label} | `{spec['version']}` | `{spec['name']}` | {received or '—'} |")
    lines += [
        "",
        "## Results by question",
        "",
        "The F1 and cost columns count valid non-root versions relative to the root. "
        "Reruns include the root and all other valid versions of each selected question. "
        "A dash indicates an unavailable or inapplicable value. Select a question ID to see "
        "[version changes and reruns](versions.md). See the [full records](versions.jsonl) "
        "for predictions and execution details.",
        "",
        "| Question ID | Nodes | Max depth | Proposals | Higher F1 | "
        "Lower cost without F1 loss | Reruns | Stop reason |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for qid, q in by_query.items():
        n = q["compared"]
        improved = f"{q['improved']}/{n}" if n else "—"
        cheaper = f"{q['cheaper']}/{n}" if n else "—"
        reruns = f"{q['rerun_count']}/{q['planned_reruns']}" if q["planned_reruns"] else "—"
        reason = q["stop_reason"]
        lines.append(
            f"| [`{qid}`](versions.md#{qid}) | {q['node_count']} | {_show(q['max_depth'])} | "
            f"{q['proposal_outcomes'].total()} | {improved} | {cheaper} | {reruns} | "
            f"{_STOP_REASONS.get(reason, reason)} |"
        )
    return "\n".join(lines) + "\n"


def report(folder: Path) -> None:
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "queries.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    capacity = run["config"]["search"]["max_nodes"]
    by_query, versions, models = _analyze(folder, manifest, summary, capacity)
    totals = _aggregate(by_query.values())
    output = folder / "report"
    output.mkdir(exist_ok=True)
    data = {
        "run_id": run["run_id"], "offline": run["offline"], "status": summary["status"],
        "usage": summary["usage"], "unadmitted_candidates": summary["unadmitted_candidates"],
        "node_count": summary["node_count"], "proposal_count": summary["proposal_count"],
        "proposal_outcomes": summary["proposal_outcomes"], "rerun_count": summary["rerun_count"],
        "response_models": models, "totals": totals, "queries": by_query,
    }
    (output / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "versions.jsonl").open("w", encoding="utf-8") as file:
        for qid in by_query:
            for version in versions[qid]:
                file.write(json.dumps(version, ensure_ascii=False) + "\n")
    (output / "versions.md").write_text(_version_markdown(manifest, versions), encoding="utf-8")
    (output / "report.md").write_text(
        _markdown(run, summary, by_query, totals, capacity, models), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare saved HotpotQA workflow versions.")
    parser.add_argument("run_dir", type=Path)
    report(parser.parse_args().run_dir)
