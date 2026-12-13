# -*- coding: utf-8 -*-
# @Date    : 14/12/2026 00:34
# @Author  : lingyu
# @Desc    : JSONL records for model calls and workflow executions.

import json
from pathlib import Path
from uuid import uuid4


class RunRecords:
    def __init__(self, task: str, root: str | Path = "runs") -> None:
        self.run_id = str(uuid4())
        self.run_dir = Path(root) / task / self.run_id
        self.run_dir.mkdir(parents=True)

    def write_call(self, call: dict) -> None:
        self._append("calls.jsonl", call)

    def write_execution(self, execution: dict) -> None:
        self._append("executions.jsonl", execution)

    def _append(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
