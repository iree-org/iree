# Copyright 2020 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Converter class for converting Bazel BUILD files to CMakeLists.txt files.

See bazel_to_cmake.py for usage.
"""

# pylint: disable=missing-docstring
# pylint: disable=invalid-name
# pylint: disable=unused-argument
# pylint: disable=exec-used

import itertools
import re
import os
import pathlib

import bazel_to_cmake_targets

# Maps Bazel string_flag labels to CMake variable names. Used by
# flag_values in iree_hal_executable rules and CTS macros to resolve
# {PLACEHOLDER} template variables to ${CMAKE_VARIABLE} references.
_BUILD_SETTING_CMAKE_VARIABLES = {
    "//build_tools/bazel:rocm_test_target": "IREE_ROCM_TEST_TARGET_CHIP",
}

# Maps Bazel platform labels (from both select() conditions and
# target_compatible_with) to CMake platform condition values.
_PLATFORM_CMAKE_SYSTEM_NAME = {
    # select() condition labels (config_setting in build_tools/bazel/).
    "//build_tools/bazel:iree_is_android": "Android",
    "//build_tools/bazel:iree_is_generic_riscv64": "Generic",
    "//build_tools/bazel:iree_is_linux": "Linux",
    "//build_tools/bazel:iree_is_macos": "Darwin",
    "//build_tools/bazel:iree_is_wasm": "wasm_32",
    "//build_tools/bazel:iree_is_windows": "Windows",
    # target_compatible_with constraint labels.
    "@platforms//os:android": "Android",
    "@platforms//os:linux": "Linux",
    "@platforms//os:macos": "Darwin",
    "@platforms//os:windows": "Windows",
    # CPU architecture constraints.
    "@platforms//cpu:aarch64": "arm_64",
    "@platforms//cpu:wasm32": "wasm_32",
}

_COMPILER_PLUGIN_CMAKE_OPTIONS = {
    "//compiler/plugins:input_stablehlo_enabled": "IREE_INPUT_STABLEHLO",
    "//compiler/plugins:input_torch_enabled": "IREE_INPUT_TORCH",
    "//compiler/plugins:input_tosa_enabled": "IREE_INPUT_TOSA",
    "//compiler/plugins:hal_target_cuda_enabled": "IREE_TARGET_BACKEND_CUDA",
    "//compiler/plugins:hal_target_hexagon_enabled": "IREE_TARGET_BACKEND_HEXAGON",
    "//compiler/plugins:hal_target_llvm_cpu_enabled": "IREE_TARGET_BACKEND_LLVM_CPU",
    "//compiler/plugins:hal_target_metal_spirv_enabled": "IREE_TARGET_BACKEND_METAL_SPIRV",
    "//compiler/plugins:hal_target_rocm_enabled": "IREE_TARGET_BACKEND_ROCM",
    "//compiler/plugins:hal_target_vmvx_enabled": "IREE_TARGET_BACKEND_VMVX",
    "//compiler/plugins:hal_target_vulkan_spirv_enabled": "IREE_TARGET_BACKEND_VULKAN_SPIRV",
}


class ConditionSelect:
    """Represents a supported conditional value from a Bazel select().

    Carries the full condition→value mapping so that the rule handler can emit
    CMake if/elseif/else blocks for platform- or option-specific values.
    """

    def __init__(self, conditions):
        # conditions: dict mapping condition labels to value lists.
        # Includes "//conditions:default" if present.
        self.conditions = conditions

    def __radd__(self, other):
        """Support: unconditional_list + ConditionSelect(...)."""
        if isinstance(other, list):
            return MixedDeps(unconditional=list(other), selects=[self])
        return NotImplemented

    def __add__(self, other):
        """Support: ConditionSelect(...) + unconditional_list."""
        if isinstance(other, list):
            return MixedDeps(unconditional=list(other), selects=[self])
        return NotImplemented


class MixedDeps:
    """A deps value containing both unconditional entries and ConditionSelects.

    Created by list + ConditionSelect concatenation in BUILD file exec context.
    The rule handler splits this into a normal DEPS block (unconditional) plus
    CMake variable(s) for the conditional portions.
    """

    def __init__(self, unconditional, selects):
        self.unconditional = unconditional  # List of dep labels.
        self.selects = selects  # List of ConditionSelect objects.

    def __add__(self, other):
        """Support: MixedDeps + list (e.g., cfg.py injecting extra deps)."""
        if isinstance(other, list):
            return MixedDeps(
                unconditional=self.unconditional + other,
                selects=list(self.selects),
            )
        return NotImplemented

    def __radd__(self, other):
        """Support: list + MixedDeps."""
        if isinstance(other, list):
            return MixedDeps(
                unconditional=other + self.unconditional,
                selects=list(self.selects),
            )
        return NotImplemented


class BuildFileFunctions(object):
    """Object passed to `exec` that has handlers for BUILD file functions."""

    def __init__(
        self,
        *,
        converter: "Converter",
        targets: bazel_to_cmake_targets.TargetConverter,
        build_dir: str,
        repo_root: str = "",
    ):
        self._converter = converter
        self._targets = targets
        self._build_dir = build_dir
        self._repo_root = repo_root
        self._custom_initialize()

    def _custom_initialize(self):
        pass

    # ------------------------------------------------------------------------- #
    # Conversion utilities, written to reduce boilerplate and allow for reuse   #
    # between similar rule conversions (e.g. cc_library and cc_binary).         #
    # ------------------------------------------------------------------------- #

    def _expand_cmake_var(self, var):
        return "${" + var + "}"

    def _convert_string_arg_block(self, name, value, quote=True):
        #  NAME
        #    "value"
        if value is None:
            return ""
        if quote:
            return f'  {name}\n    "{value}"\n'
        else:
            return f"  {name}\n    {value}\n"

    # Match Bazel's timeout values
    # https://docs.bazel.build/versions/main/test-encyclopedia.html
    _timeout_map = {
        "short": 60,
        "moderate": 300,
        "long": 900,
        "eternal": 3600,
    }

    def _should_skip_target(self, tags=None, **kwargs):
        if tags and "skip-bazel_to_cmake" in tags:
            return True
        return False

    def _convert_platform_condition(self, constraint_label):
        """Returns a CMake condition string for a platform constraint label."""
        if constraint_label == "//build_tools/bazel:iree_is_wasm":
            return (
                'EMSCRIPTEN OR IREE_ARCH STREQUAL "wasm_32" '
                'OR IREE_ARCH STREQUAL "wasm_64"'
            )
        cmake_name = _PLATFORM_CMAKE_SYSTEM_NAME.get(constraint_label)
        if not cmake_name:
            return None
        # CPU architecture constraints use IREE_ARCH; OS constraints use
        # CMAKE_SYSTEM_NAME.
        if constraint_label.startswith("@platforms//cpu:"):
            return f'IREE_ARCH STREQUAL "{cmake_name}"'
        return f'CMAKE_SYSTEM_NAME STREQUAL "{cmake_name}"'

    def _convert_select_condition(self, label):
        """Returns a CMake condition string for a supported select condition."""
        condition = self._convert_platform_condition(label)
        if condition:
            return condition
        return _COMPILER_PLUGIN_CMAKE_OPTIONS.get(label)

    def _emit_platform_guard_begin(self, target_compatible_with):
        """Emits platform guards for target_compatible_with."""
        if not target_compatible_with:
            return

        # Handle ConditionSelect from select() in target_compatible_with.
        # Example: select({"@platforms//os:linux": [], "@platforms//os:macos": [],
        #                  "//conditions:default": ["@platforms//:incompatible"]})
        # Conditions with empty list are compatible; default with incompatible
        # means "only build when one of the explicitly listed conditions matches".
        if isinstance(target_compatible_with, ConditionSelect):
            compatible_conditions = []
            for label, value in target_compatible_with.conditions.items():
                if label == "//conditions:default":
                    continue
                # Empty list means compatible for this condition.
                if value == []:
                    condition = self._convert_select_condition(label)
                    if condition:
                        compatible_conditions.append(condition)
            if compatible_conditions:
                combined = " OR ".join(compatible_conditions)
                self._converter.body += f"if({combined})\n"
            return

        # target_compatible_with is a list of constraints (typically one).
        conditions = []
        for label in target_compatible_with:
            cond = self._convert_select_condition(label)
            if cond:
                conditions.append(cond)
            else:
                self._convert_unimplemented_function("target_compatible_with", label)
                return
        # Multiple constraints are AND-ed (all must be satisfied).
        combined = " AND ".join(conditions)
        self._converter.body += f"if({combined})\n"

    def _emit_platform_guard_end(self, target_compatible_with):
        """Emits endif() to close a target_compatible_with guard."""
        if not target_compatible_with:
            return

        # Handle ConditionSelect: check if any compatible conditions were found.
        if isinstance(target_compatible_with, ConditionSelect):
            has_compatible = any(
                label != "//conditions:default"
                and value == []
                and self._convert_select_condition(label)
                for label, value in target_compatible_with.conditions.items()
            )
            if has_compatible:
                self._converter.body = self._converter.body.rstrip("\n") + "\n"
                self._converter.body += f"endif()\n\n"
            return

        # Only emit if all labels are recognized (same check as begin).
        if all(
            self._convert_select_condition(label) for label in target_compatible_with
        ):
            # Strip trailing blank line from the target body so endif() is
            # adjacent to the closing paren.
            self._converter.body = self._converter.body.rstrip("\n") + "\n"
            self._converter.body += f"endif()\n\n"

    def _convert_platform_select_deps(self, name, deps):
        """Handles deps that may contain ConditionSelect entries.

        If deps is a plain list, returns (converted_deps_block, "").
        If deps is a MixedDeps or ConditionSelect, emits a CMake variable
        with if/elseif/else blocks before the target and returns
        (converted_deps_block_with_variable, variable_block).
        """
        if deps is None:
            return self._convert_target_list_block("DEPS", None), ""
        if isinstance(deps, ConditionSelect):
            deps = MixedDeps(unconditional=[], selects=[deps])
        if not isinstance(deps, MixedDeps):
            return self._convert_target_list_block("DEPS", deps), ""

        # Emit a CMake variable for the conditional deps.
        var_name = f"_{name}_platform_deps"
        var_block = f'set({var_name} "")\n'

        for ps in deps.selects:
            first = True
            for label, values in ps.conditions.items():
                if label == "//conditions:default":
                    continue
                cond = self._convert_select_condition(label)
                if not cond:
                    self._convert_unimplemented_function("select condition", label)
                    continue
                keyword = "if" if first else "elseif"
                var_block += f"{keyword}({cond})\n"
                cmake_targets = []
                for t in values:
                    cmake_targets.extend(self._convert_target(t))
                for ct in sorted(cmake_targets):
                    var_block += f"  list(APPEND {var_name} {ct})\n"
                first = False
            # Default branch.
            default_values = ps.conditions.get("//conditions:default", [])
            if default_values:
                var_block += "else()\n"
                cmake_targets = []
                for t in default_values:
                    cmake_targets.extend(self._convert_target(t))
                for ct in sorted(cmake_targets):
                    var_block += f"  list(APPEND {var_name} {ct})\n"
            var_block += "endif()\n"

        # Build the DEPS block: unconditional deps + the variable reference.
        all_deps = list(deps.unconditional) + [f"${{{var_name}}}"]
        deps_block = self._convert_target_list_block("DEPS", deps.unconditional)
        # Append the variable reference to the deps block.
        if deps_block:
            # Insert the variable ref before the closing of the DEPS block.
            deps_block = deps_block.rstrip("\n") + f"\n    ${{{var_name}}}\n"
        else:
            deps_block = f"  DEPS\n    ${{{var_name}}}\n"

        return deps_block, var_block

    def _convert_timeout_arg_block(self, name, value):
        if value is None:
            return ""
        value = self._timeout_map[value]
        return f"  {name}\n    {value}\n"

    def _convert_string_list_block(self, name, values, quote=True, sort=False):
        # Note this deliberately distinguishes between an empty list (argument
        # explicitly specified) and None (argument left as default).
        if values is None:
            return ""

        if sort:
            values = sorted(values)

        if quote:
            values_list = "\n".join([f'    "{v}"' for v in values])
        else:
            values_list = "\n".join([f"    {v}" for v in values])

        return f"  {name}\n{values_list}\n"

    def _convert_option_block(self, option, option_value):
        if option_value:
            # Note: this is a truthiness check as well as an existence check, e.g.
            # Bazel `testonly = False` will be handled correctly by this condition.
            return f"  {option}\n"
        else:
            return ""

    def _convert_target_block(self, name, target):
        if target is None:
            return ""

        # Convert the target name from its Bazel name to the corresponding CMake name.
        # The specific conversion pattern depends on the target location. In general,
        # Bazel targets are fully qualified and use slashes as delimiters, while
        # targets in CMake are rooted on subtrees and use _ (with :: aliases).
        cmake_aliases = self._targets.convert_target(target)
        if len(cmake_aliases) != 1:
            raise ValueError(
                f"Expected a CMake alias from {target}. Got {cmake_aliases}"
            )
        target = cmake_aliases[0]
        # Replace aliased :: target names with their explicit _ names.
        target = target.replace("::", "_")
        return self._convert_string_arg_block(name, target, quote=False)

    def _filegroup_dep_filename(self, src):
        return f"{src}.stamp"

    def _normalize_label(self, src):
        """
        Convert label to file path suitable for CMake to use as a dependency.
        """

        # Bazel allows srcs to reference targets in the current package (leading
        # ':') or in other packages (leading '//'). We map that to paths by:
        # - dropping any leading ':' as in:
        #      ':generated.c' -> 'generated.c'
        # - replacing any leading '//' by '${PROJECT_SOURCE_DIR}/' or
        #   '${PROJECT_BINARY_DIR}/' and any internal ':' by '/', as in:
        #      '//path/to/package:source.c'
        #      -> '${PROJECT_SOURCE_DIR}/path/to/package/source.c'
        #      '//path/to/package:generated.c'
        #      -> '${PROJECT_BINARY_DIR}/path/to/package/generated.c'
        pkg_root_relative_label = src.startswith("//")
        src = src.lstrip("/").lstrip(":").replace(":", "/")
        if not pkg_root_relative_label:
            return src
        # Repo-root-relative labels (//pkg:file) resolve from the repo root,
        # not from the current package directory.
        check_dir = self._repo_root if self._repo_root else self._build_dir
        if os.path.exists(os.path.join(check_dir, src)):
            return f"${{PROJECT_SOURCE_DIR}}/{src}"
        else:
            return f"${{PROJECT_BINARY_DIR}}/{src}"

    def _convert_srcs_block(self, srcs, is_generated=False, block_name="SRCS"):
        if not srcs:
            return ""

        srcs = [
            (
                self._normalize_label(s)
                if s.startswith("$") or os.path.splitext(s)[1]
                else self._filegroup_dep_filename(self._normalize_label(s))
            )
            for s in srcs
        ]

        return self._convert_string_list_block(block_name, srcs, sort=True)

    def _convert_td_file_block(self, td_file):
        if td_file.startswith("//iree"):
            # TODO: This should be generalized for out of tree.
            # Bazel `//iree/dir/td_file.td`
            # -> CMake `${IREE_ROOT_DIR}/iree/dir/td_file.td
            # Bazel `//iree/dir/IR:td_file.td`
            # -> CMake `${IREE_ROOT_DIR}/iree/dir/IR/td_file.td
            td_file = td_file.replace("//iree", "${IREE_ROOT_DIR}/iree")
            td_file = td_file.replace(":", "/")
        return self._convert_string_arg_block("TD_FILE", td_file)

    def _convert_tbl_outs_block(self, tbl_outs):
        outs_list = "\n".join(
            [f"    {' '.join(flags)} {value}" for flags, value in tbl_outs]
        )
        return f"  OUTS\n{outs_list}\n"

    def _convert_tblgen_block(self, tblgen):
        if tblgen.endswith("iree-tblgen"):
            return "  TBLGEN\n    IREE\n"
        else:
            return ""

    def _convert_target(self, target):
        """Returns a list of targets that correspond to the specified Bazel target.
        Note that this must be a list because some targets have a one to many mapping.
        """
        return self._targets.convert_target(target)

    def _convert_single_target(self, target):
        replacement_targets = self._convert_target(target)
        if len(replacement_targets) != 1:
            raise RuntimeError(
                f"Expected single target replacement for {target},"
                f" but got multiple: {replacement_targets}"
            )
        return replacement_targets[0]

    def _convert_single_target_block(self, name, target):
        mapped_target = self._convert_single_target(target)
        return self._convert_string_arg_block(name, mapped_target, quote=False)

    def _convert_target_list_block(self, list_name, targets, omit_empty=False):
        if targets is None:
            return ""

        #  DEPS
        #    package1::target1
        #    package1::target2
        #    package2::target
        targets = [self._convert_target(t) for t in targets]
        # Flatten lists
        targets = list(itertools.chain.from_iterable(targets))
        # Remove duplicates
        targets = set(targets)
        # Remove Falsey (None and empty string) values
        targets = list(filter(None, targets))
        if omit_empty and not targets:
            return ""

        return self._convert_string_list_block(
            list_name, targets, sort=True, quote=False
        )

    def _local_cts_testdata_lib_deps(self, deps):
        if isinstance(deps, MixedDeps):
            deps = deps.unconditional
        if not deps:
            return []
        return [
            dep
            for dep in deps
            if isinstance(dep, str)
            and dep.startswith(":testdata_")
            and dep.endswith("_lib")
        ]

    def _emit_optional_local_cts_testdata_guard_begin(self, deps):
        testdata_deps = self._local_cts_testdata_lib_deps(deps)
        if not testdata_deps:
            return False

        optional_targets = []
        for dep in testdata_deps:
            for target in self._convert_target(dep):
                if target.startswith("::"):
                    target = "${_IREE_OPTIONAL_TESTDATA_PACKAGE_NS}" + target
                optional_targets.append(target)

        if not optional_targets:
            return False

        conditions = " AND ".join(
            f"TARGET {target}" for target in sorted(set(optional_targets))
        )
        self._converter.body += (
            f"iree_package_ns(_IREE_OPTIONAL_TESTDATA_PACKAGE_NS)\n"
            f"if({conditions})\n"
        )
        return True

    def _emit_optional_local_cts_testdata_guard_end(self, did_emit_guard):
        if did_emit_guard:
            self._converter.body += "endif()\n\n"

    def _convert_includes_block(self, includes):
        if not includes:
            return ""
        dirs = []
        for include in includes:
            dirs.append(
                "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/%s>" % (include,)
            )
            dirs.append(
                "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/%s>" % (include,)
            )
        return self._convert_string_list_block("INCLUDES", dirs, sort=False, quote=True)

    def _convert_unimplemented_function(self, function, details=""):
        message = f"Unimplemented {function}: {details}"
        if not self._converter.first_error:
            self._converter.first_error = NotImplementedError(message)
        # Avoid submitting the raw results from non-strict runs. These are still
        # useful but are generally not safe to submit as-is. An upstream check
        # prevents changes with this phrase from being submitted.
        # Written as separate literals to avoid the check triggering here.
        submit_blocker = "DO" + " NOT" + " SUBMIT."
        self._converter.body += f"# {submit_blocker} {message}\n"

    # ------------------------------------------------------------------------- #
    # Function handlers that convert BUILD definitions to CMake definitions.    #
    #                                                                           #
    # Names and signatures must match 1:1 with those expected in BUILD files    #
    # except that default values for optional arguments should generally be     #
    # `None` so we don't set them unnecessarily in the CMakeLists.txt files.    #
    # Each function that may be found in a BUILD file must be listed here.      #
    # ------------------------------------------------------------------------- #

    # Functions with no mapping to CMake. Just ignore these.
    def alias(self, *args, **kwargs):
        pass

    def bool_flag(self, *args, **kwargs):
        pass

    def load(self, *args, **kwargs):
        """Attempts to bind constants from loaded .bzl files.

        Bazel load() imports names from .bzl files into the BUILD file's
        namespace. The converter can evaluate simple .bzl files that contain
        only Python-compatible constant assignments (lists, dicts, strings)
        and bind the requested names. Complex .bzl files with Starlark-
        specific constructs silently fall back to no-op behavior.
        """
        if len(args) < 2:
            return
        bzl_label = args[0]
        names = args[1:]

        # Resolve the .bzl file path from its label.
        if bzl_label.startswith(":"):
            abs_path = os.path.join(self._build_dir, bzl_label[1:])
        elif bzl_label.startswith("//"):
            # "//path/to/pkg:file.bzl" -> "path/to/pkg/file.bzl"
            rel = bzl_label[2:].replace(":", "/")
            abs_path = os.path.join(self._repo_root, rel)
        else:
            return  # External repositories — can't resolve.

        if not os.path.isfile(abs_path):
            return

        try:
            namespace = {}
            with open(abs_path) as f:
                exec(f.read(), namespace)
            for name in names:
                if name in namespace and hasattr(self, "_exec_namespace"):
                    # Only bind names not already provided by converter
                    # handlers. This avoids overwriting converter methods
                    # (like enforce_glob) with Starlark implementations that
                    # reference native.glob() and other unavailable builtins.
                    if name not in self._exec_namespace:
                        self._exec_namespace[name] = namespace[name]
        except Exception:
            pass  # .bzl uses Starlark features — fall back to no-op.

    def package(self, **kwargs):
        pass

    def iree_build_test(self, **kwargs):
        pass

    def iree_assert_no_dependency(self, **kwargs):
        pass

    def test_suite(self, **kwargs):
        pass

    def config_setting(self, **kwargs):
        pass

    def exports_files(self, *args, **kwargs):
        pass

    def iree_td_library(self, *args, **kwargs):
        """Ignores iree_td_library - no CMake equivalent needed.

        Transitive .td dependencies are automatically tracked via depfiles
        generated by tablegen, so we don't need explicit td_library targets.
        """
        pass

    # Technically we could do something with a CMake equivalent but we have no use
    # case.
    def py_binary(self, *args, **kwargs):
        pass

    def py_library(self, *args, **kwargs):
        pass

    def py_test(self, *args, **kwargs):
        pass

    def iree_py_test(self, *args, **kwargs):
        pass

    def filegroup(self, name, srcs, **kwargs):
        if not srcs:
            return

        # Converting a dependency on a filegroup requires either using the
        # transitive dependency to the actual file or creating a similar
        # abstraction in CMake.
        #
        # One way of doing the transitive dependency is peeking in the build
        # file that defines a given filegroup but goes against the current
        # design where each build file is processed independently.
        #
        # Alternatively, the build file that defines a filegroup could set a
        # variable with the list of all the files in the filegroup which the
        # CMakeLists.txt corresponding to the using build file would use.
        # However that requires the variable to be defined before the
        # add_directory() for the corresponding using CMakeLists.txt which is
        # not a given.
        #
        # Instead, we generate a custom command that creates a stamp file that
        # acts as an abstraction to the filegroup. The using CMakeLists.txt
        # then creates a file dependency on that stamp file. We also need a
        # custom target in the same CMakeLists.txt to ensure a rule for the
        # custom command is actually created as per add_custom_command
        # documentation.
        depends_block = self._convert_srcs_block(srcs, block_name="DEPENDS")
        stamp_file = self._filegroup_dep_filename(name)
        self._converter.body += (
            f"add_custom_command(OUTPUT {stamp_file}\n"
            f"    COMMAND ${{CMAKE_COMMAND}} -E touch {stamp_file}\n"
            f"{depends_block}"
            f")\n\n"
            f"add_custom_target({name}\n"
            f"    DEPENDS {stamp_file}\n"
            f")\n\n"
        )

    def sh_binary(self, name, **kwargs):
        if self._should_skip_target(**kwargs):
            return
        self._convert_unimplemented_function("sh_binary", name)

    def wasm_cc_library(
        self,
        name,
        srcs=None,
        module=None,
        deps=None,
        testonly=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_string_list_block("SRCS", srcs, sort=True)
        module_block = self._convert_string_arg_block("MODULE", module)
        deps_block = self._convert_target_list_block("DEPS", deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_wasm_cc_library(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{module_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f"  PUBLIC\n)\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_wasm_cc_library(self, **kwargs):
        """Direct handler for iree_wasm_cc_library (loaded from .bzl)."""
        self.wasm_cc_library(**kwargs)

    def wasm_entry(
        self,
        name,
        main=None,
        srcs=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        main_block = self._convert_string_arg_block("MAIN", main)
        srcs_block = self._convert_string_list_block("SRCS", srcs, sort=True)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_wasm_entry(\n"
            f"{name_block}"
            f"{main_block}"
            f"{srcs_block}"
            f"  PUBLIC\n)\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_wasm_entry(self, **kwargs):
        """Direct handler for iree_wasm_entry (loaded from .bzl)."""
        self.wasm_entry(**kwargs)

    def wasm_cc_binary(
        self,
        name,
        main=None,
        srcs=None,
        deps=None,
        copts=None,
        defines=None,
        linkopts=None,
        testonly=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        # Emit as a standard iree_cc_binary for the C side, plus a
        # wasm bundle step. For now, emit the cc_binary and add a comment
        # noting the JS bundling is handled at build time.
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        deps_block = self._convert_target_list_block("DEPS", deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)
        main_block = self._convert_string_arg_block("MAIN", main)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_wasm_cc_binary(\n"
            f"{name_block}"
            f"{main_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_wasm_cc_binary(self, **kwargs):
        """Direct handler for iree_wasm_cc_binary (loaded from .bzl)."""
        self.wasm_cc_binary(**kwargs)

    def wasm_cc_test(
        self,
        name,
        main=None,
        srcs=None,
        deps=None,
        copts=None,
        defines=None,
        linkopts=None,
        testonly=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        deps_block = self._convert_target_list_block("DEPS", deps)
        main_block = self._convert_string_arg_block("MAIN", main)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_wasm_cc_test(\n"
            f"{name_block}"
            f"{main_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{deps_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_wasm_cc_test(self, **kwargs):
        """Direct handler for iree_wasm_cc_test (loaded from .bzl)."""
        self.wasm_cc_test(**kwargs)

    def enforce_glob(self, files, include, exclude=None, **kwargs):
        # Mirrors build_tools/bazel/enforce_glob.bzl so a stale list fails here.
        build_dir = pathlib.Path(self._build_dir)
        matched = set()
        for pattern in include:
            matched.update(
                p.relative_to(build_dir).as_posix()
                for p in build_dir.glob(pattern)
                if p.is_file()
            )
        for pattern in exclude or []:
            matched.difference_update(
                p.relative_to(build_dir).as_posix() for p in build_dir.glob(pattern)
            )
        matched.discard("CMakeLists.txt")
        missing = sorted(matched - set(files))
        extra = sorted(set(files) - matched)
        if missing or extra:
            raise ValueError(
                f"enforce_glob list does not match {include}."
                f" Missing {missing}. Extra {extra}."
            )
        return files

    def glob(self, include, exclude=None, exclude_directories=1):
        if exclude_directories != 1:
            self._convert_unimplemented_function("glob", "with exclude_directories")
        if exclude is None:
            exclude = []

        glob_vars = []
        for pattern in include:
            if "**" in pattern:
                # bazel's glob has some specific restrictions about crossing package
                # boundaries. We have no uses of recursive globs. Rather than try to
                # emulate them or silently give different behavior, just error out.
                # See https://bazel.build/reference/be/functions.html#glob
                raise NotImplementedError("Recursive globs not supported")
            # Bazel `*.mlir` glob -> CMake Variable `_GLOB_X_MLIR`
            var = "_GLOB_" + pattern.replace("*", "X").replace(".", "_").upper()
            glob_vars.append(var)
            self._converter.body += (
                f"file(GLOB {var} LIST_DIRECTORIES false"
                f" RELATIVE {self._expand_cmake_var('CMAKE_CURRENT_SOURCE_DIR')}"
                f" CONFIGURE_DEPENDS {pattern})\n"
            )
        for pattern in exclude:
            if "**" in pattern:
                raise NotImplementedError("Recursive globs not supported")
            exclude_var = "_GLOB_" + pattern.replace("*", "X").replace(".", "_").upper()
            self._converter.body += (
                f"file(GLOB {exclude_var} LIST_DIRECTORIES false"
                f" RELATIVE {self._expand_cmake_var('CMAKE_CURRENT_SOURCE_DIR')}"
                f" CONFIGURE_DEPENDS {pattern})\n"
            )
            for glob_var in glob_vars:
                self._converter.body += f"list(REMOVE_ITEM {glob_var} {self._expand_cmake_var(exclude_var)})\n"
        return [self._expand_cmake_var(var) for var in glob_vars]

    # TODO(gcmn) implement these types of functions in a less hard-coded way
    def platform_trampoline_deps(self, basename, path="base"):
        return [f"//{path}/internal:{basename}_internal"]

    def select(self, d):
        # Check if all condition keys (except //conditions:default) are known
        # conditions. If so, return a ConditionSelect that the rule handler can
        # convert to CMake if/elseif/else blocks.
        non_default_keys = [k for k in d if k != "//conditions:default"]
        if non_default_keys and all(
            self._convert_select_condition(k) for k in non_default_keys
        ):
            return ConditionSelect(d)
        # Unrecognized conditions: fall back to default-only with a warning.
        self._convert_unimplemented_function("select", str(d))
        return d.get("//conditions:default", [])

    def defaulting_select(self, selector):
        """Defined in build_defs.oss.bzl as a scoped alternative to select."""
        default_value = selector.get("//conditions:default")
        if default_value is None:
            raise ValueError("bazel_to_cmake can only convert selects with a default")
        return default_value

    def cc_library(
        self,
        name,
        hdrs=None,
        textual_hdrs=None,
        srcs=None,
        copts=None,
        defines=None,
        data=None,
        deps=None,
        testonly=None,
        linkopts=None,
        includes=None,
        system_includes=None,
        alwayslink=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        if linkopts:
            self._convert_unimplemented_function("linkopts")
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        hdrs_block = self._convert_string_list_block("HDRS", hdrs, sort=True)
        textual_hdrs_block = self._convert_string_list_block(
            "TEXTUAL_HDRS", textual_hdrs, sort=True
        )
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        data_block = self._convert_target_list_block("DATA", data)
        deps_block, platform_deps_block = self._convert_platform_select_deps(name, deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)
        alwayslink_block = self._convert_option_block("ALWAYSLINK", alwayslink)
        includes_block = self._convert_includes_block(includes)
        system_includes_block = self._convert_string_list_block(
            "SYSTEM_INCLUDES", system_includes
        )

        self._emit_platform_guard_begin(target_compatible_with)
        if platform_deps_block:
            self._converter.body += platform_deps_block
        self._converter.body += (
            f"iree_cc_library(\n"
            f"{name_block}"
            f"{copts_block}"
            f"{hdrs_block}"
            f"{textual_hdrs_block}"
            f"{srcs_block}"
            f"{data_block}"
            f"{deps_block}"
            f"{defines_block}"
            f"{testonly_block}"
            f"{alwayslink_block}"
            f"{includes_block}"
            f"{system_includes_block}"
            f"  PUBLIC\n)\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_compiler_register_plugin(self, plugin_id, target):
        plugin_id_block = self._convert_string_arg_block(
            "PLUGIN_ID", plugin_id, quote=False
        )
        target_block = self._convert_single_target_block("TARGET", target)
        self._converter.body += (
            f"iree_compiler_register_plugin(\n"
            f"{plugin_id_block}"
            f"{target_block}"
            f")\n\n"
        )

    def iree_compiler_register_experimental_dynamic_plugin(
        self, plugin_id, target, compiler=None, extra_deps=None, linkopts=None, **kwargs
    ):
        if self._should_skip_target(**kwargs):
            return
        # The CMake rule selects the compiler implicitly and is gated by
        # IREE_EXPERIMENTAL_COMPILER_DYNAMIC_PLUGINS. It has no parameters
        # corresponding to extra_deps or linkopts.
        if extra_deps:
            self._convert_unimplemented_function("extra_deps", plugin_id)
        if linkopts:
            self._convert_unimplemented_function("linkopts", plugin_id)
        plugin_id_block = self._convert_string_arg_block(
            "PLUGIN_ID", plugin_id, quote=False
        )
        target_block = self._convert_single_target_block("TARGET", target)
        self._converter.body += (
            f"iree_compiler_register_dynamic_plugin(\n"
            f"{plugin_id_block}"
            f"{target_block}"
            f")\n\n"
        )

    def cc_test(
        self,
        name,
        hdrs=None,
        srcs=None,
        copts=None,
        defines=None,
        data=None,
        deps=None,
        timeout=None,
        args=None,
        tags=None,
        includes=None,
        group=None,
        resource_group=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        # Extract resource_group from tags if provided via Bazel tag convention.
        # The iree_runtime_cc_test .bzl macro encodes it as "resource_group:name".
        if not resource_group and tags:
            for tag in tags:
                if tag.startswith("resource_group:"):
                    resource_group = tag[len("resource_group:") :]
                    break
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        hdrs_block = self._convert_string_list_block("HDRS", hdrs, sort=True)
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        data_block = self._convert_target_list_block("DATA", data, omit_empty=True)
        deps_block, platform_deps_block = self._convert_platform_select_deps(name, deps)
        args_block = self._convert_string_list_block("ARGS", args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)
        includes_block = self._convert_includes_block(includes)
        group_block = self._convert_string_arg_block("GROUP", group)
        resource_group_block = self._convert_string_arg_block(
            "RESOURCE_GROUP", resource_group, quote=False
        )

        self._emit_platform_guard_begin(target_compatible_with)
        did_emit_testdata_guard = self._emit_optional_local_cts_testdata_guard_begin(
            deps
        )
        if platform_deps_block:
            self._converter.body += platform_deps_block
        self._converter.body += (
            f"iree_cc_test(\n"
            f"{name_block}"
            f"{hdrs_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{data_block}"
            f"{deps_block}"
            f"{args_block}"
            f"{labels_block}"
            f"{timeout_block}"
            f"{includes_block}"
            f"{group_block}"
            f"{resource_group_block}"
            f")\n\n"
        )
        self._emit_optional_local_cts_testdata_guard_end(did_emit_testdata_guard)
        self._emit_platform_guard_end(target_compatible_with)

    def cc_binary(
        self,
        name,
        srcs=None,
        data=None,
        deps=None,
        copts=None,
        defines=None,
        linkopts=None,
        testonly=None,
        includes=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        if linkopts:
            self._convert_unimplemented_function("linkopts")
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        srcs_block = self._convert_srcs_block(srcs)
        data_block = self._convert_target_list_block("DATA", data)
        deps_block, platform_deps_block = self._convert_platform_select_deps(name, deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)
        includes_block = self._convert_includes_block(includes)

        self._emit_platform_guard_begin(target_compatible_with)
        if platform_deps_block:
            self._converter.body += platform_deps_block
        self._converter.body += (
            f"iree_cc_binary(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{data_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f"{includes_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_cc_fuzz(
        self,
        name,
        srcs=None,
        data=None,
        deps=None,
        copts=None,
        defines=None,
        linkopts=None,
        tags=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        data_block = self._convert_target_list_block("DATA", data)
        deps_block, platform_deps_block = self._convert_platform_select_deps(name, deps)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        linkopts_block = self._convert_string_list_block("LINKOPTS", linkopts)
        labels_block = self._convert_string_list_block("LABELS", tags)

        self._emit_platform_guard_begin(target_compatible_with)
        if platform_deps_block:
            self._converter.body += platform_deps_block
        self._converter.body += (
            f"iree_cc_fuzz(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{data_block}"
            f"{deps_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{linkopts_block}"
            f"{labels_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_runtime_cc_fuzz(self, **kwargs):
        self.iree_cc_fuzz(**kwargs)

    def iree_compiler_cc_fuzz(self, **kwargs):
        self.iree_cc_fuzz(**kwargs)

    def iree_c_embed_data(
        self,
        name,
        srcs,
        c_file_output,
        h_file_output,
        testonly=None,
        strip_prefix=None,
        flatten=None,
        identifier=None,
        deps=None,
        **kwargs,
    ):
        if self._should_skip_target(**kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        c_file_output_block = self._convert_string_arg_block(
            "C_FILE_OUTPUT", c_file_output
        )
        h_file_output_block = self._convert_string_arg_block(
            "H_FILE_OUTPUT", h_file_output
        )
        testonly_block = self._convert_option_block("TESTONLY", testonly)
        strip_prefix_block = self._convert_option_block("STRIP_PREFIX", strip_prefix)
        identifier_block = self._convert_string_arg_block("IDENTIFIER", identifier)
        flatten_block = self._convert_option_block("FLATTEN", flatten)
        deps_block = self._convert_target_list_block("DEPS", deps)

        self._converter.body += (
            f"iree_c_embed_data(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{deps_block}"
            f"{c_file_output_block}"
            f"{h_file_output_block}"
            f"{identifier_block}"
            f"{testonly_block}"
            f"{strip_prefix_block}"
            f"{flatten_block}"
            f"  PUBLIC\n)\n\n"
        )

    def iree_bitcode_library(
        self, name, arch, srcs, internal_hdrs=None, copts=None, out=None
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        arch_block = self._convert_string_arg_block("ARCH", arch, quote=False)
        out_block = self._convert_string_arg_block("OUT", out, quote=True)
        hdrs_block = self._convert_srcs_block(internal_hdrs, block_name="INTERNAL_HDRS")
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)

        self._converter.body += (
            f"iree_bitcode_library(\n"
            f"{name_block}"
            f"{arch_block}"
            f"{out_block}"
            f"{hdrs_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f")\n\n"
        )

    def iree_amdgpu_binary(
        self, name, target, arch, srcs, internal_hdrs=[], copts=[], linkopts=[]
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        target_block = self._convert_string_arg_block("TARGET", target, quote=False)
        arch_block = self._convert_string_arg_block("ARCH", arch, quote=False)
        hdrs_block = self._convert_srcs_block(internal_hdrs, block_name="INTERNAL_HDRS")
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        linkopts_block = self._convert_string_list_block(
            "LINKOPTS", linkopts, sort=False
        )

        self._converter.body += (
            f"iree_amdgpu_binary(\n"
            f"{name_block}"
            f"{target_block}"
            f"{arch_block}"
            f"{hdrs_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{linkopts_block}"
            f")\n\n"
        )

    def iree_hexagon_interface(self, name, idl, **kwargs):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        idl_block = self._convert_string_arg_block("IDL", idl)

        self._converter.body += (
            f"iree_hexagon_interface(\n" f"{name_block}" f"{idl_block}" f")\n\n"
        )

    def iree_hexagon_dsp_library(
        self, name, srcs, interface, arch="v79", copts=None, linkopts=None, **kwargs
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        interface_block = self._convert_target_block("INTERFACE", interface)
        arch_block = self._convert_string_arg_block("ARCH", arch, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        linkopts_block = self._convert_string_list_block(
            "LINKOPTS", linkopts, sort=False
        )

        self._converter.body += (
            f"iree_hexagon_dsp_library(\n"
            f"{name_block}"
            f"{interface_block}"
            f"{arch_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f"{linkopts_block}"
            f")\n\n"
        )

    def iree_hal_amdgpu_source_device_binaries(self):
        self._converter.body += (
            "# Source-built AMDGPU device binary targets are wired manually by\n"
            "# runtime/src/iree/hal/drivers/amdgpu/device/binaries/CMakeLists.txt.\n\n"
        )

    def iree_cuda_bitcode_library(
        self, name, cuda_arch, srcs, internal_hdrs=None, copts=None
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        cuda_arch_block = self._convert_string_arg_block(
            "CUDA_ARCH", cuda_arch, quote=False
        )
        srcs_block = self._convert_srcs_block(srcs)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)

        self._converter.body += (
            f"iree_bitcode_library(\n"
            f"{name_block}"
            f"{cuda_arch_block}"
            f"{srcs_block}"
            f"{copts_block}"
            f")\n\n"
        )

    def iree_amdgpu_bitcode_library(self, name, gpu_arch, srcs, copts=None, out=None):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        gpu_arch_block = self._convert_string_arg_block(
            "GPU_ARCH", gpu_arch, quote=False
        )
        srcs_block = self._convert_srcs_block(srcs)
        out_block = self._convert_string_arg_block("OUT", out, quote=True)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)

        self._converter.body += (
            f"iree_amdgpu_bitcode_library(\n"
            f"{name_block}"
            f"{gpu_arch_block}"
            f"{srcs_block}"
            f"{out_block}"
            f"{copts_block}"
            f")\n\n"
        )

    def iree_link_bitcode(self, name, bitcode_files):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        bitcode_files_block = self._convert_srcs_block(
            [f.replace(":", "/") for f in bitcode_files]
        )

        self._converter.body += (
            f"iree_link_bitcode(\n" f"{name_block}" f"{bitcode_files_block}" f"\n)\n\n"
        )

    def iree_bytecode_module(
        self,
        name,
        src,
        module_name=None,
        flags=None,
        compile_tool=None,
        c_identifier=None,
        static_lib_path=None,
        deps=None,
        testonly=None,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        src_block = self._convert_string_arg_block("SRC", src)
        module_name_block = self._convert_string_arg_block(
            "MODULE_FILE_NAME", module_name
        )
        c_identifier_block = self._convert_string_arg_block(
            "C_IDENTIFIER", c_identifier
        )
        static_lib_block = self._convert_string_arg_block(
            "STATIC_LIB_PATH", static_lib_path
        )
        compile_tool_block = self._convert_target_block("COMPILE_TOOL", compile_tool)
        flags_block = self._convert_string_list_block("FLAGS", flags)
        deps_block = self._convert_target_list_block("DEPS", deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._converter.body += (
            f"iree_bytecode_module(\n"
            f"{name_block}"
            f"{src_block}"
            f"{module_name_block}"
            f"{c_identifier_block}"
            f"{compile_tool_block}"
            f"{static_lib_block}"
            f"{flags_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f"  PUBLIC\n)\n\n"
        )

    def iree_vmasm_module(
        self,
        name,
        src,
        module_name=None,
        assemble_tool=None,
        c_identifier=None,
        deps=None,
        testonly=None,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        src_block = self._convert_string_arg_block("SRC", src)
        module_name_block = self._convert_string_arg_block(
            "MODULE_FILE_NAME", module_name
        )
        assemble_tool_block = self._convert_target_block("ASSEMBLE_TOOL", assemble_tool)
        c_identifier_block = self._convert_string_arg_block(
            "C_IDENTIFIER", c_identifier
        )
        deps_block = self._convert_target_list_block("DEPS", deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._converter.body += (
            f"iree_vmasm_module(\n"
            f"{name_block}"
            f"{src_block}"
            f"{module_name_block}"
            f"{assemble_tool_block}"
            f"{c_identifier_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f"  PUBLIC\n)\n\n"
        )

    def iree_hal_executable(
        self,
        name,
        src,
        target_device,
        flags=None,
        executable_name=None,
        compile_tool=None,
        linker_tool=None,
        c_identifier=None,
        deps=None,
        testonly=None,
        **kwargs,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        src_block = self._convert_string_arg_block("SRC", self._normalize_label(src))
        target_device_block = self._convert_string_arg_block(
            "TARGET_DEVICE", target_device
        )
        executable_name_block = self._convert_string_arg_block(
            "EXECUTABLE_FILE_NAME", executable_name
        )
        c_identifier_block = self._convert_string_arg_block(
            "C_IDENTIFIER", c_identifier
        )
        compile_tool_block = self._convert_target_block("COMPILE_TOOL", compile_tool)
        flags_block = self._convert_string_list_block("FLAGS", flags)
        deps_block = self._convert_target_list_block("DEPS", deps)
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._converter.body += (
            f"iree_hal_executable(\n"
            f"{name_block}"
            f"{src_block}"
            f"{target_device_block}"
            f"{executable_name_block}"
            f"{c_identifier_block}"
            f"{compile_tool_block}"
            f"{flags_block}"
            f"{deps_block}"
            f"{testonly_block}"
            f"  PUBLIC\n)\n\n"
        )

    def iree_hal_executables(
        self,
        name,
        srcs,
        target_device,
        flags=None,
        identifier=None,
        compile_tool=None,
        testonly=None,
        **kwargs,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        target_device_block = self._convert_string_arg_block(
            "TARGET_DEVICE", target_device
        )
        identifier_block = self._convert_string_arg_block("IDENTIFIER", identifier)
        compile_tool_block = self._convert_target_block("COMPILE_TOOL", compile_tool)
        flags_block = self._convert_string_list_block("FLAGS", flags)
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._converter.body += (
            f"iree_hal_executables(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{target_device_block}"
            f"{identifier_block}"
            f"{compile_tool_block}"
            f"{flags_block}"
            f"{testonly_block}"
            f"  PUBLIC\n)\n\n"
        )

    def iree_hal_cts_testdata(
        self,
        format_name,
        target_device,
        identifier,
        backend_name,
        format_string,
        testdata,
        flags=None,
        flag_values=None,
        data=None,
        testonly=None,
        **kwargs,
    ):
        # Resolve {PLACEHOLDER} template variables from flag_values.
        # Build settings map to CMake variables; file targets (not in the
        # mapping) have their flags stripped since CMake auto-discovers
        # platform libraries via findPlatformLibDirectory().
        if flag_values:
            file_templates = set()
            for placeholder, label in flag_values.items():
                cmake_var = _BUILD_SETTING_CMAKE_VARIABLES.get(label)
                template = "{" + placeholder + "}"
                if cmake_var is not None:
                    cmake_ref = "${" + cmake_var + "}"
                    format_string = format_string.replace(template, cmake_ref)
                    if flags:
                        flags = [f.replace(template, cmake_ref) for f in flags]
                else:
                    file_templates.add(template)
            if flags and file_templates:
                flags = [f for f in flags if not any(t in f for t in file_templates)]

        name_block = self._convert_string_arg_block(
            "FORMAT_NAME", format_name, quote=False
        )
        target_device_block = self._convert_string_arg_block(
            "TARGET_DEVICE", target_device
        )
        identifier_block = self._convert_string_arg_block("IDENTIFIER", identifier)
        backend_name_block = self._convert_string_arg_block(
            "BACKEND_NAME", backend_name
        )
        # Bracket-quote C expressions like "embedded-elf-" IREE_ARCH so CMake
        # leaves them alone. If placeholder substitution produced a CMake
        # variable reference, use a normal quoted argument so the generated
        # testdata registration contains the configured value instead of the
        # literal ${...} token.
        if "${" in format_string:
            escaped_format_string = format_string.replace("\\", "\\\\").replace(
                '"', '\\"'
            )
            format_string_block = f'  FORMAT_STRING\n    "{escaped_format_string}"\n'
        else:
            format_string_block = f"  FORMAT_STRING\n    [=[{format_string}]=]\n"
        flags_block = self._convert_string_list_block("FLAGS", flags)

        # Convert Bazel label to CMake directory path.
        # "//runtime/src/iree/hal/cts/testdata:executable_srcs"
        #   -> "${PROJECT_SOURCE_DIR}/runtime/src/iree/hal/cts/testdata"
        testdata_dir = testdata.split(":")[0].lstrip("/")
        testdata_dir_block = (
            f'  TESTDATA_DIR\n    "${{PROJECT_SOURCE_DIR}}/{testdata_dir}"\n'
        )

        self._converter.body += (
            f"iree_hal_cts_testdata(\n"
            f"{name_block}"
            f"{target_device_block}"
            f"{identifier_block}"
            f"{backend_name_block}"
            f"{format_string_block}"
            f"{testdata_dir_block}"
            f"{flags_block}"
            f")\n\n"
        )

    def iree_hal_cts_test_suite(
        self,
        backends_lib,
        executable_formats=None,
        testdata_libs=None,
        testdata=None,
        flag_values=None,
        name="",
        args=None,
        resource_group=None,
        tags=None,
        testonly=None,
        **kwargs,
    ):
        if not resource_group and tags:
            for tag in tags:
                if tag.startswith("resource_group:"):
                    resource_group = tag[len("resource_group:") :]
                    break

        # Expand executable_formats into individual iree_hal_cts_testdata()
        # calls. The CMake function takes only flat TESTDATA_LIBS, avoiding
        # nested dict argument parsing.
        _testdata_libs = list(testdata_libs or [])
        if executable_formats:
            for format_name, config in executable_formats.items():
                self.iree_hal_cts_testdata(
                    format_name=format_name,
                    target_device=config["target_device"],
                    identifier=config["identifier"],
                    backend_name=config["backend_name"],
                    format_string=config["format_string"],
                    testdata=testdata,
                    flag_values=flag_values,
                    flags=config.get("flags"),
                )
                _testdata_libs.append(f":testdata_{format_name}_lib")

        # Use _convert_target_list_block for BACKENDS_LIB so that local
        # targets like ":backends" preserve their "::" CMake alias form.
        # (_convert_target_block replaces "::" with "_", which is wrong
        # for local package-relative references.)
        backends_block = self._convert_target_list_block(
            "BACKENDS_LIB", [backends_lib] if backends_lib else None
        )
        testdata_libs_block = self._convert_target_list_block(
            "TESTDATA_LIBS", _testdata_libs if _testdata_libs else None
        )
        name_block = (
            self._convert_string_arg_block("NAME", name, quote=False) if name else ""
        )
        args_block = self._convert_string_list_block("ARGS", args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        resource_group_block = self._convert_string_arg_block(
            "RESOURCE_GROUP", resource_group, quote=False
        )
        testonly_block = self._convert_option_block("TESTONLY", testonly)

        self._converter.body += (
            f"iree_hal_cts_test_suite(\n"
            f"{backends_block}"
            f"{testdata_libs_block}"
            f"{name_block}"
            f"{args_block}"
            f"{labels_block}"
            f"{resource_group_block}"
            f"{testonly_block}"
            f")\n\n"
        )

    def iree_flatbuffer_c_library(self, name, srcs, flatcc_args=None, includes=None):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        flatcc_args_block = self._convert_string_list_block("FLATCC_ARGS", flatcc_args)
        includes_block = self._convert_srcs_block(includes, block_name="INCLUDES")

        self._converter.body += (
            f"flatbuffer_c_library(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{flatcc_args_block}"
            f"{includes_block}"
            f"  PUBLIC\n)\n\n"
        )

    def gentbl_cc_library(
        self,
        name,
        tblgen,
        td_file,
        tbl_outs,
        td_srcs=None,
        deps=None,
        includes=None,
        strip_include_prefix=None,
        test=None,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        tblgen_block = self._convert_tblgen_block(tblgen)
        td_file_block = self._convert_td_file_block(td_file)
        outs_block = self._convert_tbl_outs_block(tbl_outs)

        self._converter.body += (
            f"iree_tablegen_library(\n"
            f"{name_block}"
            f"{td_file_block}"
            f"{outs_block}"
            f"{tblgen_block}"
            f")\n\n"
        )

    def iree_gentbl_cc_library(self, **kwargs):
        if self._should_skip_target(**kwargs):
            return
        # The bazel version of this rule adds some include directories and defs
        # that are implicitly handled by the cmake version.
        self.gentbl_cc_library(**kwargs)

    def iree_tablegen_doc(
        self,
        name,
        category,
        tblgen,
        td_file,
        tbl_outs,
        td_srcs=None,
        includes=None,
        deps=None,
        test=None,
    ):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        category_block = self._convert_string_arg_block("CATEGORY", category)
        tblgen_block = self._convert_tblgen_block(tblgen)
        td_file_block = self._convert_td_file_block(td_file)
        outs_block = self._convert_tbl_outs_block(tbl_outs)

        self._converter.body += (
            f"iree_tablegen_doc(\n"
            f"{name_block}"
            f"{category_block}"
            f"{td_file_block}"
            f"{outs_block}"
            f"{tblgen_block}"
            f")\n\n"
        )

    def iree_lit_test_suite(
        self,
        name,
        srcs,
        tools=None,
        data=None,
        tags=None,
        timeout=None,
        target_compatible_with=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        tools_block = self._convert_target_list_block("TOOLS", tools)
        data_block = self._convert_target_list_block("DATA", data)
        labels_block = self._convert_string_list_block("LABELS", tags)
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_lit_test_suite(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{tools_block}"
            f"{data_block}"
            f"{labels_block}"
            f"{timeout_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_check_single_backend_test_suite(
        self,
        name,
        srcs,
        target_backend,
        driver=None,
        compiler_flags=None,
        input_type=None,
        target_backends_and_drivers=None,
        runner_args=None,
        tags=None,
        timeout=None,
        deps=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        target_backend_block = self._convert_string_arg_block(
            "TARGET_BACKEND", target_backend
        )
        driver_block = self._convert_string_arg_block("DRIVER", driver)
        compiler_flags_block = self._convert_string_list_block(
            "COMPILER_FLAGS", compiler_flags
        )
        input_type_block = self._convert_string_arg_block("INPUT_TYPE", input_type)
        runner_args_block = self._convert_string_list_block("RUNNER_ARGS", runner_args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)
        deps_block = self._convert_string_list_block("DEPS", deps)

        self._converter.body += (
            f"iree_check_single_backend_test_suite(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{target_backend_block}"
            f"{driver_block}"
            f"{compiler_flags_block}"
            f"{input_type_block}"
            f"{runner_args_block}"
            f"{labels_block}"
            f"{timeout_block}"
            f"{deps_block}"
            f")\n\n"
        )

    def iree_check_test_suite(
        self,
        name,
        srcs,
        target_backends_and_drivers=None,
        compiler_flags=None,
        input_type=None,
        runner_args=None,
        tags=None,
        target_cpu_features_variants=None,
        timeout=None,
        deps=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        target_backends = None
        drivers = None
        if target_backends_and_drivers is not None:
            target_backends = [it[0] for it in target_backends_and_drivers]
            drivers = [it[1] for it in target_backends_and_drivers]

        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        target_backends_block = self._convert_string_list_block(
            "TARGET_BACKENDS", target_backends
        )
        drivers_block = self._convert_string_list_block("DRIVERS", drivers)
        compiler_flags_block = self._convert_string_list_block(
            "COMPILER_FLAGS", compiler_flags
        )
        input_type_block = self._convert_string_arg_block("INPUT_TYPE", input_type)
        runner_args_block = self._convert_string_list_block("RUNNER_ARGS", runner_args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        target_cpu_features_variants_block = self._convert_string_list_block(
            "TARGET_CPU_FEATURES_VARIANTS", target_cpu_features_variants
        )
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)
        deps_block = self._convert_string_list_block("DEPS", deps)

        self._converter.body += (
            f"iree_check_test_suite(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{target_backends_block}"
            f"{drivers_block}"
            f"{compiler_flags_block}"
            f"{input_type_block}"
            f"{runner_args_block}"
            f"{labels_block}"
            f"{target_cpu_features_variants_block}"
            f"{timeout_block}"
            f"{deps_block}"
            f")\n\n"
        )

    def iree_generated_e2e_runner_test(
        self,
        name,
        test_type,
        generator,
        generator_args=None,
        test_runner=None,
        target_backends_and_drivers=None,
        compiler_flags=None,
        runner_args=None,
        tags=None,
        timeout=None,
        target_cpu_features_variants=None,
        **kwargs,
    ):
        if self._should_skip_target(tags=tags, **kwargs):
            return
        target_backends = None
        drivers = None
        if target_backends_and_drivers is not None:
            target_backends = [it[0] for it in target_backends_and_drivers]
            drivers = [it[1] for it in target_backends_and_drivers]

        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        test_type_block = self._convert_string_arg_block(
            "TEST_TYPE", test_type, quote=False
        )
        # For now we assume that the generator target is a py_binary with a single
        # source .py file named like it.
        generator_py = f"{generator.split(':')[-1]}.py"
        generator_block = self._convert_string_arg_block(
            "GENERATOR", generator_py, quote=True
        )
        generator_args_block = self._convert_string_list_block(
            "GENERATOR_ARGS", generator_args
        )
        test_runner_block = self._convert_target_block("TEST_RUNNER", test_runner)
        target_backends_block = self._convert_string_list_block(
            "TARGET_BACKENDS", target_backends
        )
        drivers_block = self._convert_string_list_block("DRIVERS", drivers)
        compiler_flags_block = self._convert_string_list_block(
            "COMPILER_FLAGS", compiler_flags
        )
        runner_args_block = self._convert_string_list_block("RUNNER_ARGS", runner_args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)
        target_cpu_features_variants_block = self._convert_string_list_block(
            "TARGET_CPU_FEATURES_VARIANTS", target_cpu_features_variants
        )

        self._converter.body += (
            f"iree_generated_e2e_runner_test(\n"
            f"{name_block}"
            f"{test_type_block}"
            f"{generator_block}"
            f"{generator_args_block}"
            f"{test_runner_block}"
            f"{target_backends_block}"
            f"{drivers_block}"
            f"{compiler_flags_block}"
            f"{runner_args_block}"
            f"{labels_block}"
            f"{timeout_block}"
            f"{target_cpu_features_variants_block}"
            f")\n\n"
        )

    def native_test(
        self, name, src, args=None, data=None, env=None, tags=None, timeout=None
    ):
        if self._should_skip_target(tags=tags):
            return

        name_block = self._convert_string_arg_block("NAME", name)
        test_binary_block = self._convert_single_target_block("SRC", src)
        args_block = self._convert_string_list_block("ARGS", args)
        labels_block = self._convert_string_list_block("LABELS", tags)
        timeout_block = self._convert_timeout_arg_block("TIMEOUT", timeout)

        self._converter.body += (
            f"iree_native_test(\n"
            f"{name_block}"
            f"{args_block}"
            f"{test_binary_block}"
            f"{labels_block}"
            f")\n\n"
        )

    def cc_binary_benchmark(
        self,
        name,
        srcs=None,
        data=None,
        deps=None,
        copts=None,
        defines=None,
        linkopts=None,
        tags=None,
        testonly=True,
        target_compatible_with=None,
        # unused
        size="small",
        timeout=None,
    ):
        if self._should_skip_target(tags=tags):
            return
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        data_block = self._convert_target_list_block("DATA", data)
        deps_block = self._convert_target_list_block("DEPS", deps)
        copts_block = self._convert_string_list_block("COPTS", copts, sort=False)
        defines_block = self._convert_string_list_block("DEFINES", defines)
        linkopts_block = self._convert_string_list_block("LINKOPTS", linkopts)
        testonly_block = self._convert_option_block("TESTONLY", testonly)
        labels_block = self._convert_string_list_block("LABELS", tags)

        self._emit_platform_guard_begin(target_compatible_with)
        self._converter.body += (
            f"iree_cc_binary_benchmark(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{data_block}"
            f"{deps_block}"
            f"{copts_block}"
            f"{defines_block}"
            f"{linkopts_block}"
            f"{testonly_block}"
            f"{labels_block}"
            f")\n\n"
        )
        self._emit_platform_guard_end(target_compatible_with)

    def iree_cmake_extra_content(self, content, inline=False):
        if inline:
            self._converter.body += f"\n{content}\n"
        else:
            self._converter.header += f"\n{content}\n"

    def iree_genrule(self, name, srcs, outs, cmd):
        name_block = self._convert_string_arg_block("NAME", name, quote=False)
        srcs_block = self._convert_srcs_block(srcs)
        outs_block = self._convert_target_list_block("OUTS", outs)
        cmd_block = self._convert_string_arg_block("CMD", cmd, quote=True)

        self._converter.body += (
            f"iree_genrule(\n"
            f"{name_block}"
            f"{srcs_block}"
            f"{outs_block}"
            f"{cmd_block}"
            f")\n\n"
        )


class Converter(object):
    """Conversion state tracking and full file template substitution."""

    def __init__(self):
        # Header appears after the license block but before `iree_add_all_subdirs`.
        self.header = ""
        # Body appears after `iree_add_all_subdirs`.
        self.body = ""

        self.first_error = None

    def convert(self):
        converted_content = (
            f"{self.header}\n\n" f"iree_add_all_subdirs()\n\n" f"{self.body}"
        )

        # Cleanup newline characters. This is more convenient than ensuring all
        # conversions are careful with where they insert newlines.
        converted_content = converted_content.replace("\n\n\n", "\n")
        converted_content = converted_content.rstrip() + "\n"

        return converted_content


def GetDict(obj):
    ret = {}
    for k in dir(obj):
        if not k.startswith("_"):
            ret[k] = getattr(obj, k)
    return ret


def convert_build_file(
    build_file_code,
    repo_cfg,
    build_dir,
    allow_partial_conversion=False,
    repo_root="",
):
    converter = Converter()
    # Allow overrides of TargetConverter and BuildFileFunctions from repo cfg.
    repo_map = getattr(repo_cfg, "REPO_MAP", {})
    target_converter = getattr(
        repo_cfg, "CustomTargetConverter", bazel_to_cmake_targets.TargetConverter
    )(repo_map=repo_map)
    build_file_functions = getattr(
        repo_cfg, "CustomBuildFileFunctions", BuildFileFunctions
    )(
        converter=converter,
        targets=target_converter,
        build_dir=build_dir,
        repo_root=repo_root,
    )

    exec_namespace = GetDict(build_file_functions)
    build_file_functions._exec_namespace = exec_namespace
    exec(build_file_code, exec_namespace)
    converted_text = converter.convert()
    if not allow_partial_conversion and converter.first_error:
        raise converter.first_error  # pylint: disable=raising-bad-type
    return converted_text
