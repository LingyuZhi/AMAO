# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 15:08
# @Author  : lingyu
# @Desc    : Use the built-in AnswerGenerate operator once on the complete problem.

from ..operators import BaseWorkflow


class Workflow(BaseWorkflow):
    async def __call__(self, problem: str) -> str:
        result = await self.answer_generate(input=problem)
        return result["answer"]
