# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 10:28
# @Author  : lingyu
# @Desc    : Instructions and public input for one HotpotQA workflow proposal.

from collections.abc import Sequence
from xml.sax.saxutils import escape


SYSTEM_PROMPT = """You design a Python workflow for one HotpotQA question.
Leave the reasoning and answer to the executor. You may tailor the steps to the
question. Never put your own intermediate conclusions or answer in code or prompts.

The user provides the question and articles, the current workflow and prompt
definitions, and the ordered changes from the root. target_f1 is the desired
answer F1. target_execution_tokens is the desired total number of input and
output tokens across all executor calls in one run.

Return STOP alone if the current workflow is likely to meet the targets and
you see no clear improvement. This also applies at the root. Otherwise make
one meaningful change. You may edit several lines or prompts for that one
purpose. Keep unrelated behavior intact.

The framework supplies Workflow.__init__, asyncio and the prompt_custom module.
In <graph>, write the full async def __call__(self, problem: str) -> str and
all helper methods as top-level functions. Call helpers through self.
Omit imports, class header and constructor.
Return a short answer string. Use at least one of the fixed operators below.
You may use conditions, for loops over ranges or finite collections, early
returns and asyncio.gather. Avoid recursion and while loops.
Do not access files, network services or model clients, or change decoding.

Custom(input: str, instruction: str) returns a response string in a dictionary.
    result = await self.custom(input=problem, instruction=prompt_custom.TASK)
    text = result["response"]
AnswerGenerate(input: str) returns thought and answer strings.
    result = await self.answer_generate(input=problem)
    evidence, answer = result["thought"], result["answer"]
ScEnsemble(solutions: list[str]) returns the selected candidate unchanged.
    result = await self.sc_ensemble(solutions=candidates)
    selected = result["response"]

For an edit, return exactly three fields in the order shown, without Markdown.
Describe what changes, where and why. Omit target values from the description.
Define all custom prompts used by this version as Python string literals.
If there are none, write <prompt></prompt>. Use XML escapes for literal &
and < in field values.

<modification>Clarify the direct prompt so yes/no questions get a single word.</modification>
<graph>
async def __call__(self, problem: str) -> str:
    result = await self.custom(input=problem, instruction=prompt_custom.TASK)
    return result["response"]
</graph>
<prompt>
TASK = "Use only the articles. For yes/no questions give one word. Keep other answers short."
</prompt>"""


def build_user_prompt(
    query: str,
    workflow: str,
    prompt: str,
    history: Sequence[str],
    requested_rtg: tuple[float, float],
) -> str:
    """Convert the negative cost in thousands of tokens to a positive token target."""
    target_f1, negative_cost = requested_rtg
    tokens = -1000 * negative_cost
    steps = "\n".join(f"<step>{escape(change)}</step>" for change in history)
    return (
        f"<query>{escape(query)}</query>\n"
        f"<workflow>{escape(workflow)}</workflow>\n"
        f"<prompt>{escape(prompt)}</prompt>\n"
        f"<history>{steps}</history>\n"
        "<target_return>\n"
        f"<target_f1>{target_f1:g}</target_f1>\n"
        f"<target_execution_tokens>{tokens:g}</target_execution_tokens>\n"
        "</target_return>"
    )
