# -*- coding: utf-8 -*-
# @Date    : 30/12/2026 10:39
# @Author  : lingyu
# @Desc    : Extract a trajectory dataset from one completed search run.

import argparse
import json
import sys
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract trajectories from a saved search offline.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.trajectory import extract

    output = extract(args.run_dir)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    print(output)
    print(
        f"{summary['valid_trees']}/{summary['planned_queries']} trees, "
        f"{summary['trajectory_count']} trajectories, {summary['decision_steps']} steps "
        f"({summary['edit_steps']} EDIT, {summary['stop_steps']} STOP)"
    )
