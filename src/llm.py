# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:52
# @Author  : lingyu
# @Desc    : Shared Chat Completions client and per-execution call records.

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

from openai import APIStatusError, AsyncOpenAI


def create_client(*, base_url: str, **options) -> AsyncOpenAI:
    """Create one client for the run. The SDK reads OPENAI_API_KEY by default."""
    return AsyncOpenAI(base_url=base_url, max_retries=0, **options)


@dataclass
class ExecutionLLM:
    client: AsyncOpenAI
    model: str
    query_id: str
    node_id: str
    execution_id: str
    decoding: dict = field(default_factory=dict)
    on_call: Callable[[dict], None] | None = None
    calls: list[dict] = field(default_factory=list, init=False)

    async def __call__(self, system_prompt: str, problem: str) -> str:
        request = {
            **self.decoding,
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem},
            ],
        }
        call = {
            "call_id": str(uuid4()),
            "query_id": self.query_id,
            "node_id": self.node_id,
            "execution_id": self.execution_id,
            "role": "executor",
            "model": self.model,
            "request": request,
            "response": None,
            "input_tokens": None,
            "output_tokens": None,
            "usage_complete": False,
            "status": "in_progress",
            "failure_reason": None,
        }
        self.calls.append(call)
        try:
            response = await self.client.chat.completions.create(**request)
            call["response"] = response.model_dump(mode="json", exclude_unset=True)
            usage = call["response"].get("usage") or {}
            call["input_tokens"] = usage.get("prompt_tokens")
            call["output_tokens"] = usage.get("completion_tokens")
            call["usage_complete"] = (
                call["input_tokens"] is not None and call["output_tokens"] is not None
            )

            prediction = response.choices[0].message.content
            if not isinstance(prediction, str):
                raise ValueError("Chat completion did not return a text answer")
            call["status"] = "success"
            return prediction
        except asyncio.CancelledError:
            call["status"] = "cancelled"
            call["failure_reason"] = "Request cancelled"
            raise
        except Exception as error:
            call["status"] = "failed"
            call["failure_reason"] = f"{type(error).__name__}: {error}"
            if isinstance(error, APIStatusError):
                call["response"] = error.body
            raise
        finally:
            if self.on_call is not None:
                self.on_call(call)
