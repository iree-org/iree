#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Computes the versions and the packages of a release from its tag and the
# version files at the checked out commit, and prints them as `name=value` lines
# for candidate_release.yml and publish_pypi.yml.
#
# compute_common_version.py gives the common version X.Y.Z. The tag must be
#   * `vX.Y.Z` for a stable release, or
#   * `iree-X.Y.Z` with an optional suffix like `rc20261202` for a candidate
#     release, as schedule_candidate_release.yml and
#     oneshot_candidate_release.yml create it,
# so that a tag at a commit with other version files fails here.
# compute_local_version.py gives the compiler, runtime and core versions, with
# the suffix of the tag.
#
# Usage:
#   ./compute_release_versions.py iree-3.15.0rc20261202
#   ./compute_release_versions.py v3.15.0 --legacy-build-number 1234

import argparse
import json
import subprocess
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

THIS_DIR = Path(__file__).parent.resolve()
REPO_ROOT = THIS_DIR.parent.parent


def run(*args):
    return subprocess.check_output(args, cwd=REPO_ROOT, text=True).strip()


def version_script(script, *args):
    return run(sys.executable, THIS_DIR / script, *args)


def is_candidate_version(version, common_version):
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return str(parsed) == version and parsed.base_version == common_version


parser = argparse.ArgumentParser()
parser.add_argument("tag", help="release tag, like iree-3.15.0rc20261202 or v3.15.0")
parser.add_argument(
    "--legacy-build-number",
    help="build number in the version of iree-tools-tf and iree-tools-tflite; "
    "without it, their version is not computed",
)
args = parser.parse_args()

common_version = version_script("compute_common_version.py", "--stable-release")
candidate_version = args.tag.removeprefix("iree-")
if args.tag == f"v{common_version}":
    stable = True
    version = common_version
elif args.tag.startswith("iree-") and is_candidate_version(
    candidate_version, common_version
):
    stable = False
    version = candidate_version
else:
    sys.exit(
        f"Tag {args.tag} does not match version {common_version} from the version "
        "files at its commit."
    )

suffix = version.removeprefix(common_version)
version_args = ["--version-suffix", suffix] if suffix else ["--stable-release"]
compiler_version = version_script(
    "compute_local_version.py", REPO_ROOT / "compiler", *version_args
)
runtime_version = version_script(
    "compute_local_version.py", REPO_ROOT / "runtime", *version_args
)
core_version = version_script(
    "compute_local_version.py", REPO_ROOT / "core/python", *version_args
)
patch_release = Version(common_version).micro != 0

if stable:
    # Every release builds all packages, but a patch release only contains the
    # packages at the patch version. The others are released already. The
    # iree-tools-* packages are only released with a new minor version.
    release_packages = ["main-dist-linux"]
    pypi_packages = []
    if compiler_version == version:
        release_packages.append("py-compiler-pkg")
        pypi_packages.append("iree_base_compiler")
    if runtime_version == version:
        release_packages.append("py-runtime-pkg")
        pypi_packages.append("iree_base_runtime")
    if core_version == version:
        release_packages.append("py-core-pkg")
        pypi_packages.append("iree_base_core")
    if not patch_release:
        release_packages.append("py-tf-compiler-tools-pkg")
        pypi_packages += ["iree_tools_tf", "iree_tools_tflite"]
else:
    # A candidate release contains all packages and is not published to PyPI.
    release_packages = [
        "main-dist-linux",
        "py-compiler-pkg",
        "py-runtime-pkg",
        "py-core-pkg",
        "py-tf-compiler-tools-pkg",
    ]
    pypi_packages = []

outputs = {
    "version": version,
    "compiler-version": compiler_version,
    "runtime-version": runtime_version,
    "core-version": core_version,
    "patch-release": "true" if patch_release else "false",
    "release-packages": json.dumps(release_packages),
    "pypi-packages": json.dumps(pypi_packages),
}
if args.legacy_build_number:
    # iree-tools-tf and iree-tools-tflite have a CalVer version. Here it uses
    # the date of the commit, so that a re-run builds the same version.
    # Candidate releases get it from the workflow that creates their tag.
    commit_date = run("git", "log", "-1", "--format=%cd", "--date=format:%Y%m%d")
    outputs["legacy-version"] = f"{commit_date}.{args.legacy_build_number}"

# Printed only at the end, so that a failure leaves no outputs.
for name, value in outputs.items():
    print(f"{name}={value}")
