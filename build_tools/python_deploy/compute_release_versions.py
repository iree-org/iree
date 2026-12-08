#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Computes the versions and the packages of a release from its tag and the
# version files at the checked out commit, and prints them as `name=value` lines
# for candidate_release.yml.
#
# compute_common_version.py gives the common version X.Y.Z. The tag must be
# `iree-X.Y.Z` with an optional suffix like `rc20261202` for a candidate
# release, as schedule_candidate_release.yml and oneshot_candidate_release.yml
# create it, so that a tag at a commit with other version files fails here.
# compute_local_version.py gives the compiler, runtime and core versions, with
# the suffix of the tag.
#
# Usage:
#   ./compute_release_versions.py iree-3.15.0rc20261202

import argparse
import json
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

from compute_common_version import compute_common_version
from compute_local_version import compute_local_version

REPO_ROOT = Path(__file__).parent.resolve().parent.parent


def is_candidate_version(version, common_version):
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return str(parsed) == version and parsed.base_version == common_version


parser = argparse.ArgumentParser()
parser.add_argument("tag", help="release tag, like iree-3.15.0rc20261202")
args = parser.parse_args()

common_version = compute_common_version()
version = args.tag.removeprefix("iree-")
if not (args.tag.startswith("iree-") and is_candidate_version(version, common_version)):
    sys.exit(
        f"Tag {args.tag} does not match version {common_version} from the version "
        "files at its commit."
    )

suffix = version.removeprefix(common_version)
compiler_version = compute_local_version(REPO_ROOT / "compiler", suffix)
runtime_version = compute_local_version(REPO_ROOT / "runtime", suffix)
core_version = compute_local_version(REPO_ROOT / "core/python", suffix)
patch_release = Version(common_version).micro != 0

# A candidate release contains all packages.
release_packages = [
    "main-dist-linux",
    "py-compiler-pkg",
    "py-runtime-pkg",
    "py-core-pkg",
    "py-tf-compiler-tools-pkg",
]

outputs = {
    "version": version,
    "compiler-version": compiler_version,
    "runtime-version": runtime_version,
    "core-version": core_version,
    "patch-release": "true" if patch_release else "false",
    "release-packages": json.dumps(release_packages),
}

# Printed only at the end, so that a failure leaves no outputs.
for name, value in outputs.items():
    print(f"{name}={value}")
