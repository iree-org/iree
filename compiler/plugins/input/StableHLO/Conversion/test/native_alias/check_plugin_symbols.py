#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The host defines the plugin-facing symbol; the plugin leaves it undefined.

The preprocessing API must be available from the host compiler library.
"""

import argparse
import re
import subprocess
import sys


def symbols(nm: str, library: str) -> list[tuple[str, str]]:
    # Mach-O exposes loader exports and imports through dyld rather than an
    # ELF dynamic symbol table. Inspect that surface on both platforms.
    table_flag = "--dyldinfo-only" if sys.platform == "darwin" else "--dynamic"
    output = subprocess.run(
        [nm, table_flag, "--demangle", library],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    result = []
    for line in output.splitlines():
        # Undefined symbols have no address column; demangled names hold spaces.
        if line[:1].isspace():
            fields = line.split(maxsplit=1)
        else:
            fields = line.split(maxsplit=2)[1:]
        if len(fields) == 2:
            # The versioned namespace (IREE18::) changes between releases.
            result.append(
                (fields[0], re.sub(r"\bIREE\d+::", "", fields[1]).split("(", 1)[0])
            )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nm", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--symbol", required=True, help="Qualified function name.")
    args = parser.parse_args()
    host = [kind for kind, name in symbols(args.nm, args.host) if name == args.symbol]
    plugin = [
        kind for kind, name in symbols(args.nm, args.plugin) if name == args.symbol
    ]
    ok = "T" in host and plugin and all(kind == "U" for kind in plugin)
    print(f"host: {host} plugin: {plugin}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
