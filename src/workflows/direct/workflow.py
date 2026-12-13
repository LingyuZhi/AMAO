# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:51
# @Author  : lingyu
# @Desc    : Root workflow W0 for direct question answering.

from collections.abc import Awaitable, Callable

from .prompt import SYSTEM_PROMPT


class Workflow:
    def __init__(self, llm: Callable[[str, str], Awaitable[str]]) -> None:
        self.llm = llm

    async def __call__(self, problem: str) -> str:
        return await self.llm(SYSTEM_PROMPT, problem)
