# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 10:28
# @Author  : lingyu
# @Desc    : Request and parse a single workflow edit or stop decision.

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from xml.sax.saxutils import unescape

from openai import AsyncOpenAI

from ..llm import create_call, send_call
from ..records import RunRecords
from .prompt import SYSTEM_PROMPT, build_user_prompt


_EDIT = re.compile(
    r"<modification>(?P<modification>.*?)</modification>\s*"
    r"<graph>(?P<graph>.*?)</graph>\s*"
    r"<prompt>(?P<prompt>.*?)</prompt>",
    re.DOTALL,
)
_FIELD_TAG = re.compile(r"</?(?:modification|graph|prompt)>")


def parse_action(content: str) -> str | dict[str, str] | None:
    """Parse the final text, allowing literal Python comparisons inside graph."""
    text = content.strip()
    if text == "STOP":
        return text

    match = _EDIT.fullmatch(text)
    if not match or any(_FIELD_TAG.search(value) for value in match.groups()):
        return None
    edit = {name: unescape(value.strip()) for name, value in match.groupdict().items()}
    if not edit["modification"] or not edit["graph"]:
        return None
    return edit


@dataclass
class Orchestrator:
    client: AsyncOpenAI
    records: RunRecords
    model: str
    decoding: dict = field(default_factory=dict)

    async def propose(
        self,
        *,
        proposal_id: str,
        query_id: str,
        query: str,
        workflow: str,
        prompt: str,
        history: Sequence[str],
        requested_rtg: tuple[float, float],
    ) -> dict:
        call = create_call(
            role="orchestrator",
            model=self.model,
            decoding=self.decoding,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(query, workflow, prompt, history, requested_rtg),
            query_id=query_id,
            proposal_id=proposal_id,
        )
        content = await send_call(self.client, call, self.records.write_call)
        if call["finish_reason"] == "length":
            action = None
            rejection_reason = "truncated"
        else:
            action = parse_action(content)
            rejection_reason = "invalid_format" if action is None else None

        return {
            "proposal_id": proposal_id,
            "call_id": call["call_id"],
            "action": action,
            "rejection_reason": rejection_reason,
        }
