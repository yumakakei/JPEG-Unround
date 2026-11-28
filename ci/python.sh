#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
#   ci/python.sh
#
# Builds the C interface of the Rust implementation (crates/unround-capi, in the
# release profile), which the package's modules load; then checks and tests the
# Python package (python/), the binding of that implementation, in the micromamba
# environment of environment.yml, with the library it just built: ruff (the rules
# and the layout), mypy (strict) and pytest. The Python outside the package
# (scripts/, experiments/, ci/ and conformance/, with ruff.toml) is held to the
# same rules and types, the measures of the experiments are tested, the exact
# references of conformance/ are checked against their definitions, the tolerances
# of its cases against their bounds, and the blue-noise matrix of the dither
# against scripts/blue_noise.py.
#
# The environment is the one named jpeg-unround, which `micromamba create -f
# environment.yml` makes, or the one at the prefix in UNROUND_PYTHON_PREFIX, which
# ci/micromamba.sh makes in CI.
set -euo pipefail

cargo build --release --locked -p unround-capi

case "$(uname -s)" in
  Linux) capi=libunround_capi.so ;;
  Darwin) capi=libunround_capi.dylib ;;
  MINGW* | MSYS* | CYGWIN*) capi=unround_capi.dll ;;
  *) echo "error: this script does not know the system $(uname -s)" >&2; exit 1 ;;
esac
native=$(pwd -P)/target/release/$capi
if command -v cygpath > /dev/null; then
  native=$(cygpath --windows "$native")
fi
export UNROUND_LIBRARY=$native
echo "== UNROUND_LIBRARY=$UNROUND_LIBRARY"

if [ -n "${UNROUND_PYTHON_PREFIX:-}" ]; then
  environment=(--prefix "$UNROUND_PYTHON_PREFIX")
else
  environment=(--name jpeg-unround)
fi
in_environment() {
  micromamba run "${environment[@]}" "$@"
}

in_environment python -c "import sys, sysconfig; gil = 'free-threaded' if sysconfig.get_config_var('Py_GIL_DISABLED') else 'with the GIL'; print(sys.version.split()[0], gil)"

echo "== python/"
(
  cd python
  in_environment ruff check
  in_environment ruff format --check
  in_environment mypy
  in_environment python -X utf8 -m pytest
)

echo "== scripts/, experiments/, ci/ and conformance/"
in_environment ruff check
in_environment ruff format --check
MYPYPATH=python/src in_environment mypy --config-file python/pyproject.toml scripts experiments ci conformance
in_environment python -X utf8 -m pytest -c python/pyproject.toml experiments
in_environment python conformance/references.py --check
in_environment python scripts/blue_noise.py --check
in_environment python conformance/bounds.py --check
