#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
#   ci/rust.sh
#
# Checks and tests the Rust workspace (Cargo.toml, crates/), with the latest stable
# toolchain, which rust-toolchain.toml names: the layout (rustfmt), clippy
# with every warning an error (Cargo.toml names the lints), and the tests in
# the dev and the release profile. LLD links, by Clang as the linker driver
# (.cargo/config.toml), so the LLVM toolchain has to be first on PATH, as
# ci/setup.sh puts it. The crates of crates.io are those Cargo.lock pins (--locked
# keeps it that way).
set -euo pipefail

rustc --version
cargo --version
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --locked --release
