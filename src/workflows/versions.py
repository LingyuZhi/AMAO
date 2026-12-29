# -*- coding: utf-8 -*-
# @Date    : 29/12/2026 10:34
# @Author  : lingyu
# @Desc    : Assemble, validate and load workflow versions for one search tree.

from __future__ import annotations

import ast
import asyncio
import builtins
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from types import SimpleNamespace

from ..llm import ExecutionLLM
from .operators import OPERATORS, BaseWorkflow


_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs all any bool dict enumerate filter float int isinstance len list map max min "
        "next range reversed round set sorted str sum tuple zip "
        "Exception IndexError KeyError RuntimeError TypeError ValueError"
    ).split()
}
_ASYNCIO = {
    "gather": asyncio.gather,
    "create_task": asyncio.create_task,
    "TaskGroup": asyncio.TaskGroup,
}
_SIGNATURES = {name: inspect.signature(op.__call__) for name, op in OPERATORS.items()}
_UNSUPPORTED = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
    ast.While, ast.AsyncFor, ast.Yield, ast.YieldFrom,
)


class VersionRejected(ValueError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class _Source:
    graph: ast.Module
    prompt: ast.Module

    @cached_property
    def key(self) -> tuple[str, str]:
        return ast.dump(self.graph), ast.dump(self.prompt)


@dataclass(frozen=True)
class WorkflowVersion:
    node_id: str
    workflow_cls: Callable[[ExecutionLLM], Callable[[str], Awaitable[str]]]
    _trees: _Source | None = field(default=None, repr=False)

    @cached_property
    def _source(self) -> _Source:
        if self._trees is not None:
            return self._trees
        # The root is an imported class. Only its methods participate in edits.
        module = inspect.getmodule(self.workflow_cls)
        root = ast.parse(inspect.getsource(self.workflow_cls)).body[0]
        methods = ast.Module(body=root.body, type_ignores=[])
        prompts = getattr(module, "prompt_custom", None)
        return _Source(methods, ast.parse(inspect.getsource(prompts) if prompts else ""))

    @cached_property
    def graph(self) -> str:
        return ast.unparse(self._source.graph)

    @cached_property
    def workflow(self) -> str:
        cls = ast.ClassDef(
            name="Workflow",
            bases=[ast.Name(id="BaseWorkflow", ctx=ast.Load())],
            keywords=[],
            body=self._source.graph.body,
            decorator_list=[],
        )
        return ast.unparse(cls)

    @cached_property
    def prompt(self) -> str:
        return ast.unparse(self._source.prompt)


def _prompt_values(tree: ast.Module) -> dict[str, str]:
    """Read string definitions without running the prompt module."""
    values = {}
    for statement in tree.body:
        match statement:
            case (ast.Assign(targets=[ast.Name(id=name)])
                  | ast.AnnAssign(target=ast.Name(id=name), annotation=ast.Name(id="str"))):
                value = statement.value
            case _:
                raise VersionRejected("invalid_code", "Expected a string prompt definition")
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            raise VersionRejected("invalid_code", f"Expected a string literal for {name}")
        if name in values:
            raise VersionRejected("invalid_code", f"Duplicate prompt {name}")
        values[name] = value.value
    return values


def _check_loop(loop: ast.For) -> None:
    """A list iterator visits new elements appended during iteration."""
    iterable = loop.iter
    if isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name):
        if iterable.func.id == "enumerate" and iterable.args:
            iterable = iterable.args[0]
    if not isinstance(iterable, ast.Name):
        return
    for statement in loop.body:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            if (isinstance(target, ast.Name) and target.id == iterable.id
                    and node.func.attr in {"append", "extend", "insert"}):
                raise VersionRejected("invalid_code", f"Loop grows its own input {target.id}")


def _check_method(
    method: ast.FunctionDef | ast.AsyncFunctionDef, methods: set[str], prompts: dict[str, str]
) -> set[str]:
    args = method.args
    positional = args.posonlyargs + args.args
    if not positional or positional[0].arg != "self" or method.decorator_list:
        raise VersionRejected("invalid_code", f"Expected an instance method for {method.name}")
    if method.name == "__call__" and (
        not isinstance(method, ast.AsyncFunctionDef) or len(positional) != 2
        or args.vararg or args.kwarg or args.kwonlyargs or args.defaults
    ):
        raise VersionRejected("invalid_code", "Expected async __call__(self, problem)")
    for default in args.defaults + args.kw_defaults:
        if default is not None and not isinstance(default, ast.Constant):
            raise VersionRejected("invalid_code", "Method defaults must be literals")

    local = set()
    referenced = set()
    helpers = set()
    for node in ast.walk(method):
        if isinstance(node, _UNSUPPORTED):
            raise VersionRejected("invalid_code", f"Unsupported statement {type(node).__name__}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not method:
            raise VersionRejected("invalid_code", "Define helpers as workflow methods")
        if isinstance(node, ast.For):
            _check_loop(node)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            local.add(node.name)
        elif isinstance(node, ast.arg):
            local.add(node.arg)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                local.add(node.id)
            else:
                referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else None
            if not isinstance(node.ctx, ast.Load):
                raise VersionRejected("invalid_code", "Cannot modify object attributes")
            if owner == "self" and node.attr in methods:
                helpers.add(node.attr)
            elif (
                node.attr.startswith("_")
                or (owner == "self" and node.attr not in OPERATORS)
                or (owner == "prompt_custom" and node.attr not in prompts)
                or (owner == "asyncio" and node.attr not in _ASYNCIO)
            ):
                raise VersionRejected("invalid_code", f"Unsupported attribute {node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if (isinstance(func.value, ast.Name) and func.value.id == "self"
                    and func.attr in _SIGNATURES):
                keywords = {kw.arg: kw.value for kw in node.keywords}
                try:
                    _SIGNATURES[func.attr].bind(None, *node.args, **keywords)
                except TypeError as error:
                    raise VersionRejected("invalid_code", f"{func.attr}: {error}") from error

    unknown = referenced - local - _BUILTINS.keys() - {"asyncio", "prompt_custom"}
    if unknown:
        raise VersionRejected("invalid_code", f"Unknown name {min(unknown)}")
    return helpers


def _check_graph(graph: ast.Module, prompts: dict[str, str]) -> None:
    names = set()
    for method in graph.body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise VersionRejected("invalid_code", "The graph must contain only workflow methods")
        name = method.name
        if name in names or name in OPERATORS or (name.startswith("__") and name != "__call__"):
            raise VersionRejected("invalid_code", f"Cannot define method {name}")
        names.add(name)
    if "__call__" not in names:
        raise VersionRejected("invalid_code", "Missing async __call__")

    dependencies = TopologicalSorter()
    for method in graph.body:
        dependencies.add(method.name, *_check_method(method, names, prompts))
    try:
        dependencies.prepare()
    except CycleError as error:
        raise VersionRejected("invalid_code", "Recursive workflow methods") from error


class WorkflowVersions:
    """Track attempted versions by parent within one query's tree."""

    def __init__(self) -> None:
        self._attempted: dict[str, set[tuple[str, str]]] = {}

    def apply(
        self, parent: WorkflowVersion, action: dict[str, str], *, node_id: str
    ) -> WorkflowVersion:
        try:
            graph = ast.parse(action["graph"], filename="<graph>")
            prompt = ast.parse(action["prompt"], filename="<prompt>")
            source = _Source(graph, prompt)
            if source.key == parent._source.key:
                raise VersionRejected("no_change", "The edit matches the parent")
            attempted = self._attempted.setdefault(parent.node_id, set())
            if source.key in attempted:
                raise VersionRejected("duplicate", "Already attempted under this parent")

            values = _prompt_values(prompt)
            _check_graph(graph, values)
            code = compile(graph, "<graph>", "exec")
            namespace = {
                "__builtins__": _BUILTINS,
                "asyncio": SimpleNamespace(**_ASYNCIO),
                "prompt_custom": SimpleNamespace(**values),
            }
            methods = {}
            exec(code, namespace, methods)
            workflow_cls = type("Workflow", (BaseWorkflow,), methods)
            version = WorkflowVersion(node_id, workflow_cls, source)
            # Materialize the cached source before an execution can enter the tree.
            _ = version.workflow
        except (SyntaxError, RecursionError) as error:
            raise VersionRejected("invalid_code", str(error)) from error

        attempted.add(source.key)
        return version
