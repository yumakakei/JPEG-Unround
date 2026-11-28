#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
#   ci/header.sh
#
# Checks the header of the C interface (crates/unround-capi/include/unround.h),
# which C and C++ programs include: it compiles alone as C23 and as C++17, by the
# clang and the clang++ of the toolchain, with every warning below an error, and
# its structures have the sizes and offsets it asserts, which are those that the
# Rust crate asserts of its own; and every empty parameter list in it is written
# (void).
set -euo pipefail

header=crates/unround-capi/include/unround.h
warnings=(-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wcast-qual -Wundef
  -Wnewline-eof -Wreserved-identifier -Werror)
clang --version | head -n 1
clang -x c -std=c23 -fsyntax-only "${warnings[@]}" -Wmissing-prototypes -Wstrict-prototypes "$header"
clang++ -x c++ -std=c++17 -fsyntax-only "${warnings[@]}" -Wzero-as-null-pointer-constant -Wold-style-cast "$header"
# An empty parameter list, outside a comment.
if grep -nE '^[^/]*\(\)' "$header"; then
  echo "error: an empty parameter list in $header is written (void)" >&2
  exit 1
fi
echo "The header compiles as C23 and as C++17."
