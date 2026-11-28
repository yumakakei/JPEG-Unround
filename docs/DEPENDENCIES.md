<!--
SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
SPDX-License-Identifier: GPL-3.0-or-later

This file is part of JPEG-Unround. The SPDX lines name its copyright holder
and its license, in the machine-readable form of the REUSE specification: the
GNU General Public License, version 3 or any later version
(LICENSES/GPL-3.0-or-later.txt).
-->

# Dependencies

Every dependency of JPEG-Unround, and every pinned tool its build, its tests and its CI use: what it is, why it is used rather than written, its license, and its pinned version or commit. A dependency is added only with its entry here, in the same commit. Every pinned version is the latest release at the time the pin is set, but the nightly toolchain of the fuzzing, which is Keptone's.

## Libraries

The workspace takes its crates from crates.io as `Cargo.lock` pins them, and cargo always runs with `--locked`.

| Crate | Version | License | Why |
| --- | --- | --- | --- |
| png | 0.18.1 | MIT OR Apache-2.0 | PNG files, read as the levels they store (1 to 16 bits, interlaced or not) and written (8 or 16 bits) by `jpeg-unround`'s `png` module, which adds the check of an ICC profile that libpng makes of an iCCP chunk and writes that chunk itself. image-rs's codec, in Rust and fuzzed where it is made; one of the project's own, with zlib's format both ways, would cost far more. |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 | png's own, and taken directly for the zlib stream of the iCCP chunk; 0.9.1 comes in through flate2. |
| bitflags, cfg-if, crc32fast, fdeflate, flate2, adler2, simd-adler32 | 2.13.2, 1.0.5, 1.5.6, 0.3.7, 1.1.11, 2.0.1, 0.3.10 | MIT OR Apache-2.0; adler2 0BSD OR MIT OR Apache-2.0; simd-adler32 MIT | png's own. |
| zlib-rs | 0.6.9 | Zlib | In `Cargo.lock` for a feature of flate2 that nothing turns on; not built. |

JPEG files are read by the workspace's own crate, `unround-jpeg`: no crate on crates.io read them as the reconstruction needs, their quantized coefficients and the tables each component was quantized with, of every coding process, damaged data read as far as it goes with a warning of each place, within limits of pixels and scans. On 2026-11-28, oxideav-mjpeg 0.1.16 returned coefficients, but refused a file cut short and gave no warnings, no limit of scans and at most four components; oxiarc-jpeg 0.4.2 read every process but returned pixels only; dct-io 0.1.1 read baseline files alone. `unround-jpeg` was checked against libjpeg-turbo 3.2.0 on 7,900 files of every process (below), and its tests read back files of every process that its own writer makes from chosen coefficients and samples (its feature `testing`), a writer that libjpeg-turbo 3.2.0 read back as written on 26,000 files.

The fuzz targets, a crate outside the workspace (`fuzz/libfuzzer`), take libfuzzer-sys and what it needs from crates.io; `fuzz/libfuzzer/Cargo.lock` pins each of them, and `ci/fuzz.sh` checks that it is up to date. None of them is built into JPEG-Unround.

| Crate | Version | License | Why |
| --- | --- | --- | --- |
| libfuzzer-sys | 0.4.13 | (MIT OR Apache-2.0) AND NCSA | LLVM's libFuzzer, which it compiles from the sources it carries, and the macro that makes a fuzz target of a function. A fuzzer of the project's own would cost far more. |
| arbitrary | 1.5.0 | MIT OR Apache-2.0 | libfuzzer-sys's own, for targets that take structured inputs; these take bytes. |
| cc | 1.12.0 | MIT OR Apache-2.0 | libfuzzer-sys's build script compiles libFuzzer with it, by Clang (`ci/fuzz.sh`). |
| find-msvc-tools, jobserver, libc, shlex | 0.1.16, 0.1.35, 0.2.191, 2.0.1 | MIT OR Apache-2.0 | cc's own. |
| getrandom, r-efi | 0.4.3, 6.0.0 | MIT OR Apache-2.0; r-efi MIT OR Apache-2.0 OR LGPL-2.1-or-later | In `Cargo.lock` for builds on other systems; neither is built on Linux, where the fuzzing runs. |

## Toolchain

| Tool | Version | Pinned in | License | Why |
| --- | --- | --- | --- | --- |
| Rust: rustc, cargo, clippy, rustfmt | the latest stable; `rust-version` 1.98 | `rust-toolchain.toml`, `Cargo.toml` | MIT OR Apache-2.0 | The language of the workspace. |
| LLVM: Clang, LLD | 23.1.5, the latest release on 2026-11-28 with archives for Windows and macOS (23.1.6 has none for macOS yet) | `ci/setup.sh`: the SHA-256 of the Windows and macOS release archives, and the fingerprint of apt.llvm.org's signing key on Ubuntu | Apache-2.0 WITH LLVM-exception | Clang drives the link and LLD links on every system (`.cargo/config.toml`); Clang compiles the header of the C interface (`ci/header.sh`) and libFuzzer, and builds the tools compared against. |
| Rust nightly | `nightly-2026-11-16`, Keptone's | `ci/fuzz.sh` | MIT OR Apache-2.0 | cargo-fuzz builds the fuzz targets with options that only a nightly rustc takes, for the address sanitizer and the coverage that guides libFuzzer. The workspace is built by the stable toolchain alone. |
| cargo-fuzz | 0.13.2, the latest release on 2026-11-28 | `ci/fuzz.sh` | MIT OR Apache-2.0 | Builds the fuzz targets for libFuzzer (`ci/fuzz.sh setup` installs it). |
| actions/upload-artifact | v7.0.2, commit `cf430e030ddbb5b0abf93d22962f4752f3646cd9`, the latest release on 2026-11-28 | `.github/workflows/ci.yml`, `.github/workflows/fuzz.yml` | MIT | GitHub's own action, and the only action the CI uses: it keeps a run's fuzzing corpora and the inputs that failed, for the next run to carry on from and to replay. |
| REUSE tool | Ubuntu's package | — | GPL-3.0-or-later | Checks that every file names its copyright holder and license. |
| CMake, Ninja | the runners' | — | BSD-3-Clause; Apache-2.0 | Build the tools compared against (below). |

## Python

The Python package, its tests and the experiments run in the micromamba environment of `environment.yml`, which pins each package of conda-forge (Python 3.14.7, NumPy, SciPy, scikit-image, Pillow, tifffile, matplotlib, pytest, Hypothesis, ruff, mypy) and, from PyPI, jpeglib 1.0.2, whose builds of libjpeg read the coefficients that the tests compare with `unround.jpeg`'s.

## Tools compared against, and the test data

`scripts/comparison-tools/CMakeLists.txt` fetches and builds, each at a commit it names in full: jpeg2png, jpeg-quantsmooth (jpegqs) and Knusperli, which the experiments compare with; mozjpeg's cjpeg and libjpeg-turbo 3.2.0's cjpeg, djpeg and jpegtran, which make the test data; and the zlib, libpng and lodepng they take. None of their code is in this repository, and none of it is built into JPEG-Unround.
