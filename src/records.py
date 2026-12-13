# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : Model call and execution records, and the run summary.

import json
from pathlib import Path
from uuid import uuid4


class RunRecords:
    def __init__(self, task: str, root: str | Path = "runs") -> None:
        self.run_id = str(uuid4())
        self.run_dir = Path(root) / task / self.run_id
        self.run_dir.mkdir(parents=True)
        self.interrupted_executions: list[dict] = []

    def write_call(self, call: dict) -> None:
        self._append("calls.jsonl", call)

    def write_execution(self, execution: dict) -> None:
        self._append("executions.jsonl", execution)
        # Failed and cancelled evaluations raise instead of returning their records.
        if execution["status"] in ("failed", "cancelled"):
            self.interrupted_executions.append(execution)

    def write_summary(self, summary: dict) -> None:
        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def _append(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
