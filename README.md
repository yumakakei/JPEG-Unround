<!--
SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
SPDX-License-Identifier: GPL-3.0-or-later

This file is part of JPEG-Unround. The SPDX lines name its copyright holder
and its license, in the machine-readable form of the REUSE specification: the
GNU General Public License, version 3 or any later version
(LICENSES/GPL-3.0-or-later.txt).
-->

# JPEG-Unround

A JPEG decoder that removes compression artifacts by optimization, without machine learning. A JPEG file holds each DCT coefficient of the picture rounded to a multiple of its quantization step; JPEG-Unround takes each as the interval it was rounded from, and of the pictures whose coefficients lie in every interval -- the quantization constraint set -- it finds the one that total generalized variation (TGV) finds most natural, by the primal-dual method of Chambolle and Pock. The picture it returns is binary64, its coefficients within the file's intervals exactly, as an encoder of the original could have made the file.

English | [日本語](README.ja.md)

## What it is

- **Exact to the file.** Every DCT coefficient of the result lies within its quantization interval, `[(q - 1/2) Q, (q + 1/2) Q]`, checked in binary64 (or within the slack that `--slack` gives). What is rational -- the levels, the steps, the intervals without slack -- is computed exactly and is the same to the last bit everywhere ([docs/MATH.md](docs/MATH.md), Arithmetic).
- **Bit for bit.** The result goes out as a TIFF of binary64 samples, the values the solver left, neither rounded nor clamped; colour is solved in YCbCr and given as the RGB of JFIF's conversion, or as the YCbCr itself. 8- and 16-bit PNG and PNM are rounded from it, by an ordered dither of blue noise or by rounding.
- **Of every kind of file.** The reader, `unround-jpeg`, reads every coding process of ITU-T T.81 but the hierarchical ones and lossless arithmetic coding -- sequential and progressive DCT of 8 or 12 bits, Huffman- or arithmetic-coded, and lossless of 2 to 16 bits -- damaged data as far as it goes, and was checked against libjpeg-turbo on 7,900 files of every process. DCT files of 8 or 12 bits, in grey, YCbCr, RGB, CMYK or YCCK, of any sampling factors, are reconstructed in the units of their own samples, the inks of CMYK and YCCK as a TIFF of CMYK; a lossless file, and a PNG file, alike within the intervals of its rounded samples.
- **Free.** Every value the model and the solvers use is an option with a documented default: the method (TGV, TV, the MMSE decoder, a subgradient method of jpeg2png's kind), the weights, the steps of the solver, when it stops ([docs/CLI.md](docs/CLI.md)).
- **Fast.** The solver's loops are vector code of the full width of each build -- AVX2 and FMA on x86-64 (x86-64-v3), a build of its own for AVX-512, NEON on AArch64 -- and it solves on several threads, to the last bit as on one.

Compared with jpeg2png, jpegqs and Knusperli on 1,512 test files, it gives the best 8-bit PSNR of them all on most: on 286 of the 288 photographs that libjpeg-turbo encoded in 4:2:0, and on 285 of the 288 in grey ([experiments/results/comparison.md](experiments/results/comparison.md)).

## Where it stands

The reference implementation is the Rust workspace: the library, the command line `unround`, and the C interface, which C and C++ programs include (`crates/unround-capi/include/unround.h`) and the Python package calls through ctypes (`python/`, `import unround`).

| Crate | What it holds |
| --- | --- |
| `unround-jpeg` | JPEG files read as their quantized DCT coefficients, or as their samples where they are lossless, with the sampling factors, the colour space, the ICC profile and the EXIF orientation |
| `jpeg-unround` | The reconstruction: the model, the solvers, the output in TIFF, PNG and PNM, and the command line `unround` |
| `unround-capi` | The C interface, `unround.h`, which holds all the unsafe code |

## The specification

- [docs/MATH.md](docs/MATH.md): the model and its algorithms, the only statement of them. The code follows it, and a change of the mathematics is made there first.
- [docs/CLI.md](docs/CLI.md): the command line, whose options are the library's.
- [conformance/](conformance/README.md): the cases that every implementation reproduces, with tolerances derived from bounds of rounding error, and exact references.
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md): what JPEG-Unround depends on, why, under which license, and at which version.
- [experiments/results/](experiments/results/): the measurements that chose the defaults, and the comparisons.

## Building and testing

The latest stable Rust, and Clang and LLD: Clang drives the link and LLD links on every system (`.cargo/config.toml`). The CI pins LLVM 23.1.5 (`ci/setup.sh`). The builds for x86-64 are for x86-64-v3 (AVX2 and FMA); the builds for macOS, for Apple silicon and macOS 26.0 and later.

```bash
cargo build --release --locked
```

```bash
target/release/unround photo.jpg photo.tif
```

```bash
bash ci/rust.sh
```

`ci/rust.sh` checks the layout and clippy with every warning an error, and runs the tests in the dev and the release profile. `ci/header.sh` compiles the C interface's header as C23 and as C++17, `ci/vectorization.sh` checks the vector code, and `ci/avx512.sh` builds for AVX-512. `ci/python.sh` tests the Python package in the micromamba environment of `environment.yml`. `ci/fuzz.sh setup` installs the nightly toolchain and the cargo-fuzz that the fuzzing pins, and `ci/fuzz.sh <seconds> <corpora> <crashes>` fuzzes the JPEG reader and the PNG reader and writer with libFuzzer on Linux for x86-64, each for that many seconds; the CI does so for a minute each on every push, and for thirty minutes each every day. `scripts/comparison-tools.sh` builds the tools compared against, and libjpeg-turbo's and mozjpeg's encoders, which make the test data.

## License

JPEG-Unround is free software under the GNU General Public License, version 3 or any later version (`LICENSES/GPL-3.0-or-later.txt`). Each file names its copyright holder and license in the form of the [REUSE](https://reuse.software/) specification, which `reuse lint` checks.
