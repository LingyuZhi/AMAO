# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 10:13
# @Author  : lingyu
# @Desc    : Fixed HotpotQA operators and per-execution workflow initialization.

import json

from ..llm import ExecutionLLM


_ANSWER_GENERATE = (
    "Answer the question using only the provided information. "
    "Return only a JSON object with two string fields. "
    'In "thought", briefly explain the evidence for your answer. '
    'In "answer", give only the short final answer.'
)
_SC_ENSEMBLE = (
    "Select the best-supported answer from the numbered candidates. "
    "Consider the evidence and agreement among candidates. "
    "Return only the number of the selected candidate."
)


class _Operator:
    def __init__(self, llm: ExecutionLLM) -> None:
        self._llm = llm


class Custom(_Operator):
    async def __call__(self, input: str, instruction: str) -> dict[str, str]:
        return {"response": await self._llm(instruction, input)}


class AnswerGenerate(_Operator):
    async def __call__(self, input: str) -> dict[str, str]:
        result = json.loads(await self._llm(_ANSWER_GENERATE, input))
        thought, answer = result["thought"], result["answer"]
        if not isinstance(thought, str) or not isinstance(answer, str):
            raise ValueError("AnswerGenerate requires string fields 'thought' and 'answer'")
        return {"thought": thought, "answer": answer}


class ScEnsemble(_Operator):
    async def __call__(self, solutions: list[str]) -> dict[str, str]:
        if not solutions:
            raise ValueError("ScEnsemble requires at least one candidate")
        candidates = "\n\n".join(
            f"{number}. {solution}" for number, solution in enumerate(solutions, start=1)
        )
        choice = int(await self._llm(_SC_ENSEMBLE, candidates))
        if not 1 <= choice <= len(solutions):
            raise ValueError(f"ScEnsemble selected an invalid candidate number: {choice}")
        return {"response": solutions[choice - 1]}


OPERATORS = {
    "custom": Custom,
    "answer_generate": AnswerGenerate,
    "sc_ensemble": ScEnsemble,
}


class BaseWorkflow:
    def __init__(self, llm: ExecutionLLM) -> None:
        for name, operator in OPERATORS.items():
            setattr(self, name, operator(llm))
