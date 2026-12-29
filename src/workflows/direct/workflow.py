# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:51
# @Author  : lingyu
# @Desc    : Root workflow W0 for direct question answering.

from ..operators import BaseWorkflow
from . import prompt as prompt_custom


class Workflow(BaseWorkflow):
    async def __call__(self, problem: str) -> str:
        result = await self.custom(input=problem, instruction=prompt_custom.SYSTEM_PROMPT)
        return result["response"]
