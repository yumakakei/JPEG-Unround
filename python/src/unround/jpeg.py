# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
"""JPEG files read as the reconstruction takes them, through the C interface (unround_jpeg_read).

A file's components come back with their quantized DCT coefficients and the table each
was quantized with, or in the lossless process with their samples; with the sampling
factors, the colour space, the ICC profile and the EXIF orientation. Every coding process
of ITU-T T.81 but the hierarchical ones and lossless arithmetic coding is read: sequential
and progressive DCT of 8 or 12 bits, Huffman- or arithmetic-coded, and lossless of 2 to
16 bits, of any number of components. The arrays are copied into NumPy arrays, which are
read-only, and the library's memory is freed before a function returns. The check of an
ICC profile that the writers of PNG and TIFF make (libpng's of an iCCP chunk) is here too.

The library is that of unround.native: the one at the path in the environment variable
UNROUND_LIBRARY, or else the one in unround/_native. ctypes releases the GIL while the
library reads, so threads read files at once.
"""

import ctypes
import enum
import functools
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "ColorSpace",
    "Component",
    "ErrorKind",
    "Image",
    "JpegError",
    "Process",
    "check_icc",
    "read",
]

_BLOCK_SIZE: Final = 64
_MESSAGE_SIZE: Final = 512
_UINT64_MAX: Final = 2**64 - 1
_INT32_MAX: Final = 2**31 - 1


class _Options(ctypes.Structure):
    _fields_ = (
        ("max_pixels", ctypes.c_uint64),
        ("max_scans", ctypes.c_int32),
        ("warnings_are_errors", ctypes.c_int32),
    )


class _Component(ctypes.Structure):
    _fields_ = (
        ("id", ctypes.c_int32),
        ("h_samp_factor", ctypes.c_int32),
        ("v_samp_factor", ctypes.c_int32),
        ("quant_table_slot", ctypes.c_int32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("width_in_blocks", ctypes.c_uint32),
        ("height_in_blocks", ctypes.c_uint32),
        ("quant_table", ctypes.c_uint16 * _BLOCK_SIZE),
        ("coefficients", ctypes.POINTER(ctypes.c_int16)),
        ("coefficient_count", ctypes.c_uint64),
        ("samples", ctypes.POINTER(ctypes.c_uint16)),
        ("sample_count", ctypes.c_uint64),
        ("point_transform", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    )


class _Image(ctypes.Structure):
    _fields_ = (
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("precision", ctypes.c_int32),
        ("process", ctypes.c_int32),
        ("arithmetic", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("num_components", ctypes.c_int32),
        ("max_h_samp_factor", ctypes.c_int32),
        ("max_v_samp_factor", ctypes.c_int32),
        ("exif_orientation", ctypes.c_int32),
        ("warnings", ctypes.c_int32),
        ("adobe_transform", ctypes.c_int32),
        ("components", ctypes.POINTER(_Component)),
        ("icc_profile", ctypes.POINTER(ctypes.c_uint8)),
        ("icc_profile_size", ctypes.c_uint64),
    )


# The sizes the header and the Rust crate assert, on the 64-bit systems JPEG-Unround
# supports.
_SIZES: Final = ((_Options, 16), (_Component, 200), (_Image, 72))


class ErrorKind(enum.IntEnum):
    """What went wrong, as unround_jpeg_status says it."""

    ARGUMENT = 1
    DECODE = 2
    UNSUPPORTED = 3
    LIMIT = 4
    MEMORY = 5
    INTERNAL = 6


class ColorSpace(enum.IntEnum):
    """The colour space of the components, as the file declares it or as JFIF's and Adobe's conventions take it."""

    OTHER = 0
    GRAYSCALE = 1
    YCBCR = 2
    RGB = 3
    CMYK = 4
    YCCK = 5


class Process(enum.IntEnum):
    """The coding process of the frame."""

    SEQUENTIAL = 0
    PROGRESSIVE = 1
    LOSSLESS = 2


class JpegError(Exception):
    """A JPEG file that could not be read, or would not."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(f"{message} ({kind.name.lower()})")
        self.kind = kind
        self.message = message


@dataclass(frozen=True, slots=True, eq=False)
class Component:
    """One component of a JPEG file.

    In the DCT processes, quant_table is the 8x8 table the component was quantized with,
    and coefficients holds its blocks, block rows from the top and blocks from the left,
    each 8x8 in natural order: element [by, bx, v, u] is the coefficient of vertical
    frequency v and horizontal frequency u, and times quant_table[v, u] it is within half a
    step of the orthonormal DCT-II of the encoder's samples, level-shifted by half their
    range. The dummy blocks that complete an MCU are not included. In the lossless process
    both are None, and samples holds the component's samples, (height, width), the point
    transform undone.
    """

    id: int
    h_samp_factor: int
    v_samp_factor: int
    quant_table_slot: int
    width: int
    height: int
    quant_table: npt.NDArray[np.uint16] | None
    coefficients: npt.NDArray[np.int16] | None
    samples: npt.NDArray[np.uint16] | None
    point_transform: int

    def levels(self) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.uint16]]:
        """The coefficients and the quantization table of the DCT processes; ValueError in the lossless one."""
        if self.coefficients is None or self.quant_table is None:
            message = f"component {self.id} is lossless: it has samples, not coefficients"
            raise ValueError(message)
        return self.coefficients, self.quant_table

    @property
    def width_in_blocks(self) -> int:
        """ceil(width / 8): the blocks across that carry image data (0 in the lossless process)."""
        return 0 if self.coefficients is None else int(self.coefficients.shape[1])

    @property
    def height_in_blocks(self) -> int:
        """ceil(height / 8) (0 in the lossless process)."""
        return 0 if self.coefficients is None else int(self.coefficients.shape[0])


@dataclass(frozen=True, slots=True, eq=False)
class Image:
    """What read() returns."""

    width: int
    height: int
    precision: int
    """The bits of a sample: 8 or 12 for the DCT processes, 2 to 16 for lossless."""
    process: Process
    arithmetic: bool
    color_space: ColorSpace
    max_h_samp_factor: int
    max_v_samp_factor: int
    exif_orientation: int
    """1 to 8 from the EXIF APP1 marker, or 0 when there is none."""
    adobe_transform: int | None
    """The transform flag of the first Adobe APP14 segment, 0 to 2, or None where there is none: a file
    of four components with one holds the complements of its inks."""
    warnings: int
    """The places where the data is damaged and was read as far as it goes."""
    warning: str
    """The first of those warnings, or an empty string."""
    components: tuple[Component, ...]
    icc_profile: bytes | None

    @property
    def progressive(self) -> bool:
        """Whether the file is progressive."""
        return self.process is Process.PROGRESSIVE

    @property
    def lossless(self) -> bool:
        """Whether the file is lossless."""
        return self.process is Process.LOSSLESS


@functools.cache
def _library() -> ctypes.CDLL:
    """The library of unround.native, with the functions of this module declared."""
    for structure, size in _SIZES:
        if ctypes.sizeof(structure) != size:
            message = f"{structure.__name__} is {ctypes.sizeof(structure)} bytes, and the interface's is {size}"
            raise RuntimeError(message)
    from unround import native  # noqa: PLC0415 -- native takes this module's types

    library = native.library()
    buffer = (ctypes.c_char_p, ctypes.c_size_t)
    library.unround_jpeg_read.argtypes = (
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_Options),
        ctypes.POINTER(_Image),
        *buffer,
    )
    library.unround_jpeg_read.restype = ctypes.c_int32
    library.unround_jpeg_image_free.argtypes = (ctypes.POINTER(_Image),)
    library.unround_jpeg_image_free.restype = None
    library.unround_check_icc.argtypes = (ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32, *buffer)
    library.unround_check_icc.restype = ctypes.c_int32
    return library


def check_icc(profile: bytes, channels: int) -> str | None:
    """Why an ICC profile does not go with a picture of that many channels (1 or 2 gray, 3 or 4 RGB), or None.

    The checks are those libpng makes of the profile of an iCCP chunk when it reads one, and drops the
    profile for; the writers of TIFF and PNG leave out a profile that fails them.
    """
    if not 0 <= channels <= _INT32_MAX:
        message = f"channels is {channels}, not 0 to 2**31 - 1"
        raise ValueError(message)
    reason = ctypes.create_string_buffer(_MESSAGE_SIZE)
    accepted = int(_library().unround_check_icc(bytes(profile), len(profile), channels, reason, _MESSAGE_SIZE))
    return None if accepted == 1 else reason.value.decode("utf-8", "replace")


def _options(max_pixels: int, max_scans: int, *, warnings_are_errors: bool) -> _Options:
    if not 0 <= max_pixels <= _UINT64_MAX:
        message = f"max_pixels is {max_pixels}, not 0 to 2**64 - 1"
        raise ValueError(message)
    if not 0 <= max_scans <= _INT32_MAX:
        message = f"max_scans is {max_scans}, not 0 to 2**31 - 1"
        raise ValueError(message)
    return _Options(max_pixels, max_scans, 1 if warnings_are_errors else 0)


def _read_only[T: np.generic](array: npt.NDArray[T]) -> npt.NDArray[T]:
    array.flags.writeable = False
    return array


def _copied[T: np.generic](pointer: object, count: int, dtype: type[T]) -> npt.NDArray[T]:
    """A copy of count values at pointer: the library's memory is freed once the image is made."""
    return np.array(np.ctypeslib.as_array(pointer, shape=(count,)), dtype=dtype, copy=True)


def _component(raw: _Component) -> Component:
    quant_table = None
    coefficients = None
    samples = None
    if raw.coefficients:
        rows, columns = int(raw.height_in_blocks), int(raw.width_in_blocks)
        values = _copied(raw.coefficients, rows * columns * _BLOCK_SIZE, np.int16)
        coefficients = _read_only(values.reshape(rows, columns, 8, 8))
        table = np.array(np.ctypeslib.as_array(raw.quant_table), dtype=np.uint16, copy=True)
        quant_table = _read_only(table.reshape(8, 8))
    if raw.samples:
        height, width = int(raw.height), int(raw.width)
        samples = _read_only(_copied(raw.samples, height * width, np.uint16).reshape(height, width))
    return Component(
        id=int(raw.id),
        h_samp_factor=int(raw.h_samp_factor),
        v_samp_factor=int(raw.v_samp_factor),
        quant_table_slot=int(raw.quant_table_slot),
        width=int(raw.width),
        height=int(raw.height),
        quant_table=quant_table,
        coefficients=coefficients,
        samples=samples,
        point_transform=int(raw.point_transform),
    )


def read(
    data: bytes | bytearray | memoryview,
    *,
    max_pixels: int = 0,
    max_scans: int = 0,
    warnings_are_errors: bool = False,
) -> Image:
    """Read the coefficients, or the samples, and the metadata of a JPEG file in memory.

    max_pixels and max_scans limit what the file may declare (0 means the defaults, 1 << 28
    pixels and 500 scans), and warnings_are_errors makes a warning of damaged data fail the
    read. A file that cannot be read raises JpegError.
    """
    library = _library()
    buffer = bytes(data)
    options = _options(max_pixels, max_scans, warnings_are_errors=warnings_are_errors)
    raw = _Image()
    message = ctypes.create_string_buffer(_MESSAGE_SIZE)
    status = int(
        library.unround_jpeg_read(buffer, len(buffer), ctypes.byref(options), ctypes.byref(raw), message, _MESSAGE_SIZE)
    )
    text = message.value.decode("utf-8", "replace")
    if status != 0:
        kind = ErrorKind(status) if status in ErrorKind else ErrorKind.INTERNAL
        raise JpegError(kind, text)
    try:
        components = tuple(_component(raw.components[index]) for index in range(int(raw.num_components)))
        icc_profile = ctypes.string_at(raw.icc_profile, int(raw.icc_profile_size)) if raw.icc_profile else None
        return Image(
            width=int(raw.width),
            height=int(raw.height),
            precision=int(raw.precision),
            process=Process(int(raw.process)),
            arithmetic=bool(raw.arithmetic),
            color_space=ColorSpace(int(raw.color_space)),
            max_h_samp_factor=int(raw.max_h_samp_factor),
            max_v_samp_factor=int(raw.max_v_samp_factor),
            exif_orientation=int(raw.exif_orientation),
            adobe_transform=None if int(raw.adobe_transform) < 0 else int(raw.adobe_transform),
            warnings=int(raw.warnings),
            warning=text,
            components=components,
            icc_profile=icc_profile,
        )
    finally:
        library.unround_jpeg_image_free(ctypes.byref(raw))
