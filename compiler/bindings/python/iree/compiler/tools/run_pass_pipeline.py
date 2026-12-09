# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path
from typing import Any, Self, Union

from iree.compiler.tools.run_iree_opt import run_iree_opt


class PassPipelineArgBuilder:
    """
    Helper class to build pass pipeline strings in a type-safe manner.

    Example usage:
        b = PassPipelineArgBuilder()
        b.builtin_module(
            b.func_func("func-pass"),
            b.with_args("pass-with-args", {"arg1": 42}))

        assert str(b) == "builtin.module(func.func(func-pass),pass-with-args{arg1=42})"
    """

    def __init__(self):
        self._current: list[str] = []

    def _pop(self, x: Union[str, "PassPipelineArgBuilder"]) -> str:
        if isinstance(x, PassPipelineArgBuilder):
            return x._current.pop(0)
        return x

    def builtin_module(self, *args: Union[str, "PassPipelineArgBuilder"]) -> Self:
        self._current.append(f"builtin.module({','.join(self._pop(x) for x in args)})")
        return self

    def func_func(self, *args: Union[str, "PassPipelineArgBuilder"]) -> Self:
        self._current.append(f"func.func({','.join(self._pop(x) for x in args)})")
        return self

    def with_args(self, pass_name: str, args: dict[str, Any]) -> str:
        if not args:
            return pass_name
        args_list: list[str] = []
        for k, v in args.items():
            if v is None:
                args_list.append(f"{k}")
            elif isinstance(v, bool):
                # LLVM's boolean option parser accepts true/false, not True/False.
                args_list.append(f"{k}={str(v).lower()}")
            else:
                args_list.append(f"{k}={v}")
        return pass_name + "{" + ",".join(args_list) + "}"

    def __str__(self) -> str:
        return self.get()

    def get(self) -> str:
        return self._current[-1] if self._current else ""

    def pass_pipeline_arg(self) -> str:
        return f"--pass-pipeline={self.get()}"


class PassPipelineRunner(PassPipelineArgBuilder):
    """
    Helper class to build and run pass pipelines in a type-safe manner.
    """

    def run_on(
        self,
        input: Path | str,
        output: Path | str,
        extra_args: list[str] | None = None,
        label: str | None = None,
    ) -> None:
        extra_args = extra_args or []
        all_args = [self.pass_pipeline_arg()] + extra_args
        run_iree_opt(input, output, all_args, label=label or f"iree-opt: {self.get()}")
