# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
"""JPEG decoding that removes compression artifacts within the quantization intervals.

The Python package of JPEG-Unround: the reference implementation (Rust), called
through its C interface, with NumPy arrays in and out. The mathematics is
docs/MATH.md's, and the options are the command line's (docs/CLI.md). A PNG file is
reconstructed alike, within the intervals of its rounded samples.

  decode    a JPEG or PNG file, its bytes, or its components as read, reconstructed (unround.native.decode)
  project   a picture made elsewhere, measured against a JPEG file's intervals and projected onto them
  read      a file's quantized coefficients and tables, or lossless samples, and sampling factors (unround.jpeg.read)
  settings  the method, the model and the solvers' options
  native    the reference implementation: reconstruction, its writers (TIFF in binary64, PNG,
            PNM), EXIF's orientations, JFIF's colour conversions, and the command line
  jpeg      JPEG files read as their coefficients, or their samples where they are lossless

python -m unround runs the command line.
"""

from unround import jpeg, native, settings
from unround.jpeg import read
from unround.native import (
    Decoded,
    Record,
    UnroundError,
    UnroundWarning,
    decode,
    oriented,
    png_bytes,
    pnm_bytes,
    project,
    solve,
    tiff_bytes,
    to_rgb,
    to_ycbcr,
)
from unround.settings import TGV, TV, DataTerm, PdhgOptions, Settings, SubgradientOptions

__all__ = [
    "TGV",
    "TV",
    "DataTerm",
    "Decoded",
    "PdhgOptions",
    "Record",
    "Settings",
    "SubgradientOptions",
    "UnroundError",
    "UnroundWarning",
    "decode",
    "jpeg",
    "native",
    "oriented",
    "png_bytes",
    "pnm_bytes",
    "project",
    "read",
    "settings",
    "solve",
    "tiff_bytes",
    "to_rgb",
    "to_ycbcr",
]
__version__ = "0.1.0"
