# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:52
# @Author  : lingyu
# @Desc    : Chat Completions requests, call records and workflow budgets.

import asyncio
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

from openai import APIStatusError, AsyncOpenAI


DEFAULT_MAX_CALLS = 8
current_query_id: ContextVar[str] = ContextVar("current_query_id")


class CallLimitExceeded(RuntimeError):
    """A workflow attempted to send more requests than its execution allows."""


def create_client(*, base_url: str, **options) -> AsyncOpenAI:
    """Create one client for the run. The SDK reads OPENAI_API_KEY by default."""
    return AsyncOpenAI(base_url=base_url, max_retries=0, **options)


def create_call(
    *,
    role: str,
    model: str,
    decoding: dict,
    system_prompt: str,
    user_prompt: str,
    **identifiers: str,
) -> dict:
    """Keep the owning proposal or execution IDs out of the model request."""
    if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
        raise TypeError("System and user messages must be strings")

    request = {
        **decoding,
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    return {
        "call_id": str(uuid4()),
        **identifiers,
        "role": role,
        "model": model,
        "request": request,
        "response": None,
        "finish_reason": None,
        "input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "usage_complete": False,
        "status": "in_progress",
        "failure_reason": None,
    }


async def send_call(
    client: AsyncOpenAI, call: dict, on_call: Callable[[dict], None] | None
) -> str:
    """Record one request and return the first choice's final text."""
    # The offline transport needs the query even when the user text is an intermediate result.
    token = current_query_id.set(call["query_id"])
    try:
        response = await client.chat.completions.create(**call["request"])
        call["response"] = response.model_dump(mode="json", exclude_unset=True)
        usage = call["response"].get("usage") or {}
        call["input_tokens"] = usage.get("prompt_tokens")
        call["output_tokens"] = usage.get("completion_tokens")
        # Reasoning tokens are already included in completion_tokens.
        details = usage.get("completion_tokens_details") or {}
        call["reasoning_tokens"] = details.get("reasoning_tokens")
        call["usage_complete"] = (
            call["input_tokens"] is not None and call["output_tokens"] is not None
        )

        choice = response.choices[0]
        call["finish_reason"] = getattr(choice, "finish_reason", None)
        content = choice.message.content
        if not isinstance(content, str):
            if call["role"] == "executor":
                raise ValueError("Chat completion did not return a text answer")
            # A proposal can run out of tokens before producing any final text.
            content = ""
        call["status"] = "success"
        return content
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
        current_query_id.reset(token)
        if on_call is not None:
            on_call(call)


@dataclass
class ExecutionLLM:
    client: AsyncOpenAI
    model: str
    query_id: str
    node_id: str
    execution_id: str
    decoding: dict = field(default_factory=dict)
    on_call: Callable[[dict], None] | None = None
    max_calls: int = DEFAULT_MAX_CALLS
    calls: list[dict] = field(default_factory=list, init=False)
    error: Exception | None = field(default=None, init=False)

    async def __call__(self, system_prompt: str, problem: str) -> str:
        if self.error is not None:
            raise self.error
        if len(self.calls) >= self.max_calls:
            self.error = CallLimitExceeded(f"Workflow exceeded {self.max_calls} calls")
            raise self.error
        call = create_call(
            role="executor",
            model=self.model,
            decoding=self.decoding,
            system_prompt=system_prompt,
            user_prompt=problem,
            query_id=self.query_id,
            node_id=self.node_id,
            execution_id=self.execution_id,
        )
        # Reserve the slot before the first await, shared by all parallel branches.
        self.calls.append(call)
        try:
            return await send_call(self.client, call, self.on_call)
        except Exception as error:
            # The first service failure takes precedence over a concurrent limit error.
            if self.error is None or isinstance(self.error, CallLimitExceeded):
                self.error = error
            raise
