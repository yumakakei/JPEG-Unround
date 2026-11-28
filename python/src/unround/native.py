# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
"""The reference implementation of JPEG-Unround (Rust), through its C interface.

crates/unround-capi/include/unround.h is the interface, and ctypes calls it. The settings
(unround.settings) go over as the command line's options (docs/CLI.md), each number
as the shortest decimal that reads back as the same double; the results come back as
NumPy arrays, copied, and the library's memory is freed before a function returns. A
writer that leaves something out -- an ICC profile that does not go with the picture
-- says so with a warning, UnroundWarning, and returns the file.

The library is the one at the path in the environment variable UNROUND_LIBRARY, or
else the one in unround/_native, where a wheel carries it; cargo build --release -p
unround-capi writes it into target/release. ctypes releases the GIL
while the library computes, so threads reconstruct files at once; an observer is
called back with the GIL held.
"""

import ctypes
import enum
import functools
import os
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from unround import _loading, jpeg
from unround.settings import TGV, TV, DataTerm, PdhgOptions, Settings, SubgradientOptions

__all__ = [
    "ABI_VERSION",
    "Decoded",
    "History",
    "LibraryNotFoundError",
    "Problem",
    "Record",
    "Solution",
    "Status",
    "Stop",
    "UnroundError",
    "UnroundWarning",
    "decode",
    "held_options",
    "main",
    "options",
    "oriented",
    "png_bytes",
    "pnm_bytes",
    "project",
    "solve",
    "tiff_bytes",
    "to_rgb",
    "to_ycbcr",
    "version",
]

type Array = npt.NDArray[np.float64]
type Observer = Callable[["Record"], bool | None]
type Source = bytes | bytearray | memoryview | str | os.PathLike[str] | jpeg.Image

ABI_VERSION: Final = 7
"""UNROUND_ABI_VERSION of the interface this module mirrors."""

_MESSAGE_SIZE: Final = 4096
_BLOCK_SIZE: Final = 64
_CHANNELS: Final = 3
_FORMAT_PNG: Final = 2
_FORMAT_LOSSLESS: Final = 3


class _Record(ctypes.Structure):
    _fields_ = (
        ("iteration", ctypes.c_uint64),
        ("gap", ctypes.c_double),
        ("primal", ctypes.c_double),
        ("dual", ctypes.c_double),
        ("channels", ctypes.c_uint64),
        ("height", ctypes.c_uint64),
        ("width", ctypes.c_uint64),
        ("canvas", ctypes.POINTER(ctypes.c_double)),
    )


class _Component(ctypes.Structure):
    _fields_ = (
        ("levels", ctypes.POINTER(ctypes.c_int16)),
        ("rows", ctypes.c_uint32),
        ("columns", ctypes.c_uint32),
        ("h_samp_factor", ctypes.c_int32),
        ("v_samp_factor", ctypes.c_int32),
        ("quant_table", ctypes.c_uint16 * _BLOCK_SIZE),
    )


class _Input(ctypes.Structure):
    _fields_ = (
        ("height", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("color_space", ctypes.c_int32),
        ("count", ctypes.c_uint32),
        ("bits", ctypes.c_uint32),
        ("adobe_transform", ctypes.c_int32),
        ("components", ctypes.POINTER(_Component)),
    )


# The sizes the interface's structures have on the 64-bit systems JPEG-Unround
# supports; the header and the Rust crate assert the same numbers.
_SIZES: Final = ((_Record, 64), (_Component, 152), (_Input, 32))

_OBSERVER: Final = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_Record))


class Status(enum.IntEnum):
    """What a function of the interface reports: unround_status."""

    OK = 0
    ARGUMENT = 1
    READ = 2
    UNSUPPORTED = 3
    OPTIONS = 4
    IO = 5
    INTERNAL = 6


class Stop(enum.IntEnum):
    """Why a solver stopped."""

    CONVERGED = 1
    """A tolerance was met."""
    ITERATIONS = 2
    """The solver took the most iterations."""
    OBSERVER = 3
    """The observer stopped it."""
    STATIONARY = 4
    """The subgradient method found a subgradient of 0."""


class UnroundError(Exception):
    """A file or arrays that were not reconstructed: the status of the interface, and its message."""

    def __init__(self, status: Status, message: str) -> None:
        super().__init__(f"{message} ({status.name.lower()})")
        self.status = status
        self.message = message

    def __reduce__(self) -> tuple[type[UnroundError], tuple[Status, str]]:
        """The error made again from its status and message: pickled, it crosses processes."""
        return (type(self), (self.status, self.message))


class LibraryNotFoundError(RuntimeError):
    """The library is not where this module looks for it, or is not of its version."""


class UnroundWarning(UserWarning):
    """What a writer left out of a file it wrote, and why."""


def _declare(library: ctypes.CDLL, name: str, result: object, *arguments: object) -> None:
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result


def _declare_all(library: ctypes.CDLL) -> None:
    size, handle, u64, i32 = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32
    doubles, u64_out, i32_out = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(u64), ctypes.POINTER(i32)
    strings, bytes_out = ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))
    message = (ctypes.c_char_p, size)
    made = (_OBSERVER, handle, ctypes.POINTER(handle), *message)
    _declare(library, "unround_abi_version", i32)
    _declare(library, "unround_version", ctypes.c_char_p)
    _declare(library, "unround_settings_new", handle, size, strings, *message)
    _declare(library, "unround_settings_free", None, handle)
    _declare(library, "unround_settings_options", size, handle, ctypes.c_char_p, size)
    _declare(library, "unround_decode", i32, ctypes.c_char_p, size, handle, *made)
    _declare(library, "unround_solve", i32, ctypes.POINTER(_Input), handle, *made)
    _declare(library, "unround_project", i32, ctypes.c_char_p, size, handle, doubles, u64, u64, u64, *made[2:])
    _declare(library, "unround_result_free", None, handle)
    _declare(library, "unround_result_picture", doubles, handle, u64_out, u64_out, u64_out)
    _declare(library, "unround_result_planes", doubles, handle, u64_out)
    _declare(library, "unround_result_color_space", i32, handle)
    _declare(library, "unround_result_canvas", doubles, handle, u64_out, u64_out, u64_out)
    _declare(library, "unround_result_components", u64, handle)
    _declare(library, "unround_result_coefficients", doubles, handle, u64, u64_out)
    _declare(library, "unround_result_problem", doubles, handle, u64, i32, u64_out)
    _declare(library, "unround_result_component", i32, handle, u64, u64_out, u64_out, u64_out, u64_out)
    _declare(library, "unround_result_solver", i32, handle, u64_out, i32_out)
    _declare(library, "unround_result_record_iterations", u64_out, handle, u64_out)
    _declare(library, "unround_result_record_values", doubles, handle, i32, u64_out)
    _declare(library, "unround_result_alpha_solver", i32, handle, u64_out, i32_out)
    _declare(library, "unround_result_alpha_record_iterations", u64_out, handle, u64_out)
    _declare(library, "unround_result_alpha_record_values", doubles, handle, i32, u64_out)
    _declare(library, "unround_result_icc_profile", ctypes.POINTER(ctypes.c_uint8), handle, u64_out)
    _declare(library, "unround_result_exif_orientation", i32, handle)
    _declare(library, "unround_result_format", i32, handle)
    _declare(library, "unround_result_bits", i32, handle)
    _declare(library, "unround_result_warning", ctypes.c_char_p, handle)
    _declare(library, "unround_result_excess", doubles, handle, u64, u64_out)
    written = (bytes_out, u64_out, *message)
    icc = (ctypes.c_char_p, u64)
    _declare(library, "unround_tiff", i32, doubles, u64, u64, u64, i32, i32, *icc, *written)
    _declare(library, "unround_png", i32, doubles, u64, u64, u64, i32, i32, i32, i32, *icc, *written)
    _declare(library, "unround_pnm", i32, doubles, u64, u64, u64, i32, i32, i32, *written)
    _declare(library, "unround_orient", i32, doubles, u64, u64, u64, i32, doubles, u64_out, u64_out, *message)
    _declare(library, "unround_bytes_free", None, ctypes.POINTER(ctypes.c_uint8), u64)
    _declare(library, "unround_to_rgb", i32, doubles, u64, u64, i32, doubles)
    _declare(library, "unround_to_ycbcr", i32, doubles, u64, u64, i32, doubles)
    _declare(library, "unround_main", i32, size, strings)


@functools.cache
def _library() -> ctypes.CDLL:
    for structure, size in _SIZES:
        if ctypes.sizeof(structure) != size:
            message = f"{structure.__name__} is {ctypes.sizeof(structure)} bytes, and the interface's is {size}"
            raise RuntimeError(message)
    path = _loading.configured("UNROUND_LIBRARY") or _loading.bundled(_loading.RUST)
    if path is None or not path.is_file():
        where = f"UNROUND_LIBRARY names {path}, where there is no file" if path else "the package holds no library"
        message = (
            f"{where}: build it with cargo build --release -p unround-capi "
            f"(it is written into target/release) and set UNROUND_LIBRARY to it"
        )
        raise LibraryNotFoundError(message)
    library = ctypes.CDLL(str(path))
    _declare_all(library)
    found = int(library.unround_abi_version())
    if found != ABI_VERSION:
        message = f"{path} is of ABI version {found}, and this module of version {ABI_VERSION}"
        raise LibraryNotFoundError(message)
    return library


def library() -> ctypes.CDLL:
    """The library, loaded once, its ABI version checked: what unround.jpeg calls too."""
    return _library()


def version() -> str:
    """The version of JPEG-Unround and of the implementation, as the library says them."""
    text: bytes = _library().unround_version()
    return text.decode("utf-8")


def _number(value: float) -> str:
    """The shortest decimal that reads back as the same double: repr, which Rust reads correctly rounded."""
    return repr(float(value))


def _data_options(data: DataTerm | tuple[DataTerm, ...]) -> list[str]:
    """The options of G: one value where every component has it, or else one for each."""
    terms = (data,) if isinstance(data, DataTerm) else data
    fields: tuple[tuple[str, Callable[[DataTerm], str]], ...] = (
        ("--mu", lambda term: "rule" if term.mu is None else _number(term.mu)),
        ("--mu-scale", lambda term: _number(term.mu_scale)),
        ("--mu-power", lambda term: _number(term.mu_power)),
        ("--mu-chroma", lambda term: _number(term.mu_chroma)),
        ("--weight-power", lambda term: _number(term.power)),
        ("--dc-weight", lambda term: _number(term.dc_weight)),
        ("--centres", lambda term: term.centres),
        ("--slack", lambda term: _number(term.slack)),
        ("--slack-cost", lambda term: _number(term.slack_cost)),
        ("--flat-weight", lambda term: _number(term.flat_weight)),
        ("--flat-levels", lambda term: str(term.flat_levels)),
        ("--flat-dc", lambda term: "any" if term.flat_dc is None else str(term.flat_dc)),
    )
    result = []
    for name, value in fields:
        values = [value(term) for term in terms]
        result += [name, values[0] if len(set(values)) == 1 else ",".join(values)]
    return result


def _pdhg_options(solver: PdhgOptions) -> list[str]:
    result = [
        "--relative-tolerance",
        _number(solver.relative_tolerance),
        "--partial-tolerance",
        _number(solver.partial_tolerance),
        "--step-product",
        _number(solver.step_product),
        "--record-every",
        str(solver.record_every),
        "--threads",
        str(solver.threads),
    ]
    if solver.iterations is not None:
        result += ["--iterations", str(solver.iterations)]
    for name, value in (
        ("--tolerance", solver.tolerance),
        ("--step-ratio", solver.step_ratio),
        ("--relaxation", solver.relaxation),
        ("--norm-squared", solver.norm_squared),
        ("--partial-radius", solver.partial_radius),
        ("--free-radius", solver.free_radius),
    ):
        if value is not None:
            result += [name, _number(value)]
    if not solver.scale_with_weight:
        result.append("--no-weight-scaling")
    return result


def _subgradient_options(method: SubgradientOptions) -> list[str]:
    result = [
        "--subgradient-iterations",
        str(method.iterations),
        "--subgradient-record-every",
        str(method.record_every),
        "--subgradient-step",
        _number(method.step),
        "--subgradient-decay",
        _number(method.decay),
    ]
    if not method.momentum:
        result.append("--no-momentum")
    return result


def options(
    settings: Settings | None = None,
    *,
    max_pixels: int = 0,
    max_scans: int = 0,
    warnings_are_errors: bool = False,
) -> list[str]:
    """The options of the command line that are the settings, and the limits of reading (docs/CLI.md).

    The weights of the channels, and whether they are coupled, are those of the method's
    model: TGV's for TGV, and TV's otherwise. The limits are those of unround.jpeg.read,
    0 for the defaults.
    """
    settings = Settings() if settings is None else settings
    weights: TV | TGV = settings.tgv if settings.method == "tgv" else settings.tv
    result = ["--method", settings.method, "--alpha", _number(settings.tv.alpha)]
    result += ["--alpha1", _number(settings.tgv.alpha1), "--alpha0", _number(settings.tgv.alpha0)]
    if weights.channel_weights is not None:
        result += ["--channel-weights", ",".join(_number(value) for value in weights.channel_weights)]
    result += ["--channels", "coupled" if weights.coupled else "apart"]
    result += _data_options(settings.data)
    result += _pdhg_options(settings.pdhg)
    result += _subgradient_options(settings.subgradient)
    if max_pixels < 0 or max_scans < 0:
        message = f"the limits of reading are at least 0, not {max_pixels} pixels and {max_scans} scans"
        raise ValueError(message)
    if max_pixels:
        result += ["--max-pixels", str(max_pixels)]
    if max_scans:
        result += ["--max-scans", str(max_scans)]
    if warnings_are_errors:
        result.append("--warnings-are-errors")
    return result


class _Settings:
    """Settings of the interface, made from options, and freed with the object."""

    def __init__(self, given: list[str]) -> None:
        self._library = _library()
        encoded = [option.encode("utf-8") for option in given]
        array = (ctypes.c_char_p * max(len(encoded), 1))(*encoded)
        message = ctypes.create_string_buffer(_MESSAGE_SIZE)
        self.handle: int | None = self._library.unround_settings_new(len(encoded), array, message, _MESSAGE_SIZE)
        if not self.handle:
            raise UnroundError(Status.OPTIONS, message.value.decode("utf-8", errors="replace"))

    def __del__(self) -> None:
        handle = getattr(self, "handle", None)
        if handle:
            self._library.unround_settings_free(handle)
            self.handle = None


def held_options(
    settings: Settings | None = None,
    *,
    max_pixels: int = 0,
    max_scans: int = 0,
    warnings_are_errors: bool = False,
) -> list[str]:
    """The settings as the library holds them, once it has taken them: every value, as options.

    Each is --name=value or --flag, each number the shortest decimal that reads back as
    the double the library holds; values not given are the library's defaults.
    """
    library = _library()
    handle = _Settings(
        options(settings, max_pixels=max_pixels, max_scans=max_scans, warnings_are_errors=warnings_are_errors)
    )
    return _held(library, handle)


def _held(library: ctypes.CDLL, handle: _Settings) -> list[str]:
    length = int(library.unround_settings_options(handle.handle, None, 0))
    buffer = ctypes.create_string_buffer(length + 1)
    if int(library.unround_settings_options(handle.handle, buffer, length + 1)) != length:
        message = "the library's options changed between two calls"
        raise RuntimeError(message)
    return buffer.value.decode("ascii").split(" ")


@dataclass(frozen=True, slots=True, eq=False)
class Record:
    """A record of the solver, as an observer sees it.

    gap is the duality gap per sample, which the tolerance is compared with; primal and
    dual are the values; canvas is a copy of the solver's canvas, (C, H, W).
    """

    iteration: int
    gap: float
    primal: float
    dual: float
    canvas: Array


@dataclass(frozen=True, slots=True, eq=False)
class Problem:
    """A component's model, as the solver took it.

    ratio is the canvas's samples per sample of the component, down and across. lower,
    upper and centres have the shape of the component's coefficients, (rows, columns, 8,
    8): the ends of the intervals and the centres of the data term. steps are the
    quantization steps and weights the data term's, (8, 8).
    """

    ratio: tuple[int, int]
    lower: Array
    upper: Array
    centres: Array
    steps: Array
    weights: Array


@dataclass(frozen=True, slots=True, eq=False)
class History:
    """The solver's records, one entry each: the iteration, and the values at the iterate after it.

    seconds is the solver's own time up to the record, not counting the records. dual is
    the dual value, -inf where the solver has none; scaling is the theta that made TGV's
    dual feasible (docs/MATH.md, 6.2), and partial_gap the gap of 6.3, NaN where not taken.
    """

    iterations: npt.NDArray[np.int64]
    seconds: Array
    primal: Array
    dual: Array
    scaling: Array
    partial_gap: Array

    @property
    def gap(self) -> Array:
        """The duality gap of each record: an upper bound of the primal value's distance to its least."""
        return np.asarray(self.primal - self.dual, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class Solution:
    """What the solver did: the iterations it took, why it stopped, and its records."""

    iterations: int
    stop: Stop
    history: History

    @property
    def converged(self) -> bool:
        """Whether a tolerance was met."""
        return self.stop is Stop.CONVERGED


@dataclass(frozen=True, slots=True, eq=False)
class Decoded:
    """A file, or arrays, reconstructed by the reference implementation.

    picture is (height, width) of greyscale, or (height, width, C) of more channels, in
    binary64, neither clamped nor rounded: of a JPEG file in YCbCr, JFIF's RGB of the
    planes; of a PNG file, its grey or RGB with its alpha last, where it has one. planes
    are the picture channel by channel, (C, height, width): of a JPEG file the canvas cut
    to the picture (the Y, Cb and Cr of a file in YCbCr), of a PNG file its colours and
    its alpha; canvas is the whole of it, (C, H, W), of a PNG file the planes.
    coefficients are each component's of a JPEG file, (rows, columns, 8, 8), within their
    intervals, and problems their models; a PNG file has none. result is the solver's,
    None for the decoder of the centres; of a PNG file, its colours' solver, and
    alpha_result its alpha's, reconstructed alone. input_format is "jpeg" or "png", and
    bits the bits of the file's samples, whose units the picture is in (8 or 12 of a JPEG
    file of the DCT, 2 to 16 of a lossless one). Of a projection (project), excess holds how
    far each coefficient of the picture given lay outside its interval, in steps, component
    by component, as the coefficients are laid out; of a lossless file, how far each sample
    of its components lay outside, in levels, (height, width) each; None otherwise.
    """

    picture: Array
    planes: Array
    canvas: Array
    color_space: jpeg.ColorSpace
    coefficients: tuple[Array, ...]
    problems: tuple[Problem, ...]
    result: Solution | None
    icc_profile: bytes | None
    exif_orientation: int
    input_format: str = "jpeg"
    bits: int = 8
    alpha_result: Solution | None = None
    excess: tuple[Array, ...] | None = None


def _copy(pointer: object, shape: tuple[int, ...]) -> Array:
    """A copy of doubles of the library, in the shape."""
    count = int(np.prod(shape, dtype=np.int64))
    if count == 0:
        return np.zeros(shape, dtype=np.float64)
    if not pointer:
        message = "the library gave no values where it has some"
        raise RuntimeError(message)
    values = np.ctypeslib.as_array(pointer, shape=(count,))
    return np.array(values, dtype=np.float64, copy=True).reshape(shape)


def _sizes(*count: int) -> tuple[ctypes.c_uint64, ...]:
    return tuple(ctypes.c_uint64() for _ in count)


def _checked(pointer: object, count: ctypes.c_uint64, shape: tuple[int, ...]) -> Array:
    if int(count.value) != int(np.prod(shape, dtype=np.int64)):
        message = f"the library gave {count.value} values where {shape} holds {int(np.prod(shape))}"
        raise RuntimeError(message)
    return _copy(pointer, shape)


def _problem(library: ctypes.CDLL, result: ctypes.c_void_p, index: int) -> tuple[Array, Problem]:
    rows, columns, down, across = _sizes(0, 1, 2, 3)
    status = library.unround_result_component(
        result, index, ctypes.byref(rows), ctypes.byref(columns), ctypes.byref(down), ctypes.byref(across)
    )
    if status != Status.OK:
        message = f"the result has no component {index}"
        raise RuntimeError(message)
    shape = (int(rows.value), int(columns.value), 8, 8)
    count = ctypes.c_uint64()
    coefficients = _checked(library.unround_result_coefficients(result, index, ctypes.byref(count)), count, shape)
    arrays = []
    for which, wanted in ((0, shape), (1, shape), (2, shape), (3, (8, 8)), (4, (8, 8))):
        arrays.append(
            _checked(library.unround_result_problem(result, index, which, ctypes.byref(count)), count, wanted)
        )
    lower, upper, centres, steps, weights = arrays
    ratio = (int(down.value), int(across.value))
    return coefficients, Problem(ratio, lower, upper, centres, steps, weights)


def _solution(library: ctypes.CDLL, result: ctypes.c_void_p, *, alpha: bool = False) -> Solution | None:
    """The solver of the result, or of its alpha."""
    solver, recorded_at, values_of = (
        (
            library.unround_result_alpha_solver,
            library.unround_result_alpha_record_iterations,
            library.unround_result_alpha_record_values,
        )
        if alpha
        else (
            library.unround_result_solver,
            library.unround_result_record_iterations,
            library.unround_result_record_values,
        )
    )
    iterations, stop = ctypes.c_uint64(), ctypes.c_int32()
    if not solver(result, ctypes.byref(iterations), ctypes.byref(stop)):
        return None
    count = ctypes.c_uint64()
    recorded = recorded_at(result, ctypes.byref(count))
    size = int(count.value)
    steps = np.array(np.ctypeslib.as_array(recorded, shape=(size,)), dtype=np.int64) if size else np.zeros(0, np.int64)
    values = [_checked(values_of(result, which, ctypes.byref(count)), count, (size,)) for which in range(5)]
    seconds, primal, dual, scaling, partial_gap = values
    history = History(steps, seconds, primal, dual, scaling, partial_gap)
    return Solution(int(iterations.value), Stop(int(stop.value)), history)


def _excess(library: ctypes.CDLL, result: ctypes.c_void_p, shapes: list[tuple[int, ...]]) -> tuple[Array, ...] | None:
    """A projection's excess, component by component; None for a reconstruction."""
    count = ctypes.c_uint64()
    measured = []
    for index, shape in enumerate(shapes):
        pointer = library.unround_result_excess(result, index, ctypes.byref(count))
        if not pointer:
            return None
        measured.append(_checked(pointer, count, shape))
    return tuple(measured) if measured else None


def _decoded(library: ctypes.CDLL, result: ctypes.c_void_p) -> Decoded:
    height, width, channels = _sizes(0, 1, 2)
    samples = library.unround_result_picture(result, ctypes.byref(height), ctypes.byref(width), ctypes.byref(channels))
    rows, columns, depth = int(height.value), int(width.value), int(channels.value)
    picture = _copy(samples, (rows, columns) if depth == 1 else (rows, columns, depth))
    planes_count, canvas_channels, canvas_height, canvas_width = _sizes(0, 1, 2, 3)
    canvas_pointer = library.unround_result_canvas(
        result, ctypes.byref(canvas_channels), ctypes.byref(canvas_height), ctypes.byref(canvas_width)
    )
    planes_pointer = library.unround_result_planes(result, ctypes.byref(planes_count))
    count = int(canvas_channels.value)
    planes = _checked(planes_pointer, planes_count, (count, rows, columns))
    canvas = _copy(canvas_pointer, (count, int(canvas_height.value), int(canvas_width.value)))
    components = [_problem(library, result, index) for index in range(int(library.unround_result_components(result)))]
    shapes = [coefficients.shape for coefficients, _ in components]
    if not shapes and int(library.unround_result_format(result)) == _FORMAT_LOSSLESS:
        # A lossless file's excess: of each component's samples, row by row.
        shapes = [(rows, columns)] * count
    excess = _excess(library, result, shapes)
    profile_size = ctypes.c_uint64()
    profile = library.unround_result_icc_profile(result, ctypes.byref(profile_size))
    warning = (library.unround_result_warning(result) or b"").decode("utf-8", "replace")
    if warning:
        # Said to the caller of decode or solve, past _reconstruct.
        warnings.warn(warning, UnroundWarning, stacklevel=4)
    return Decoded(
        picture=picture,
        planes=planes,
        canvas=canvas,
        color_space=jpeg.ColorSpace(int(library.unround_result_color_space(result))),
        coefficients=tuple(coefficients for coefficients, _ in components),
        problems=tuple(problem for _, problem in components),
        result=_solution(library, result),
        icc_profile=ctypes.string_at(profile, int(profile_size.value)) if profile else None,
        exif_orientation=int(library.unround_result_exif_orientation(result)),
        input_format="png" if int(library.unround_result_format(result)) == _FORMAT_PNG else "jpeg",
        bits=int(library.unround_result_bits(result)),
        alpha_result=_solution(library, result, alpha=True),
        excess=excess,
    )


class _Watcher:
    """The observer as the interface calls it: each record turned into a Record, and an exception kept."""

    def __init__(self, observer: Observer | None) -> None:
        self._observer = observer
        self.error: BaseException | None = None
        # A null pointer of the function's type where there is no observer: ctypes takes no None for it.
        self.callback = _OBSERVER() if observer is None else _OBSERVER(self._call)

    def _call(self, _user: int | None, pointer: ctypes._Pointer[_Record]) -> int:
        if self._observer is None or self.error is not None:
            return 1
        try:
            record = pointer.contents
            shape = (int(record.channels), int(record.height), int(record.width))
            seen = Record(
                iteration=int(record.iteration),
                gap=float(record.gap),
                primal=float(record.primal),
                dual=float(record.dual),
                canvas=_copy(record.canvas, shape),
            )
            return 1 if self._observer(seen) else 0
        except BaseException as error:  # noqa: BLE001 -- raised again once the library has returned
            self.error = error
            return 1


type _Call = Callable[[object, "ctypes._CArgObject", ctypes.Array[ctypes.c_char]], int]


def _reconstruct(call: _Call, observer: Observer | None) -> Decoded:
    """Calls unround_decode or unround_solve, and reads what they made."""
    library = _library()
    watcher = _Watcher(observer)
    result = ctypes.c_void_p()
    message = ctypes.create_string_buffer(_MESSAGE_SIZE)
    status = call(watcher.callback, ctypes.byref(result), message)
    try:
        if watcher.error is not None:
            raise watcher.error
        if status != Status.OK:
            known = status in Status.__members__.values()
            raise UnroundError(Status(status) if known else Status.INTERNAL, message.value.decode("utf-8", "replace"))
        return _decoded(library, result)
    finally:
        library.unround_result_free(result)


def decode(  # noqa: PLR0913 -- the file, the settings, the observer, and the limits of jpeg.read
    source: Source,
    settings: Settings | None = None,
    *,
    observer: Observer | None = None,
    max_pixels: int = 0,
    max_scans: int = 0,
    warnings_are_errors: bool = False,
) -> Decoded:
    """Reconstructs a JPEG file or a PNG file: its bytes or its path; or a JPEG file's components as
    unround.jpeg.read gives them.

    A PNG file, known by its signature, is reconstructed within the intervals of its rounded
    samples (docs/MATH.md, 11), by TV or TGV with mu and slack alone of the data term, its
    colours together and its alpha alone (docs/CLI.md); it takes max_pixels alone of the
    limits of reading. observer, where given, is called with each record after the first --
    of a PNG file with alpha, the colours' and then the alpha's -- and stops the solver
    where it returns True; an exception it raises stops the solver too, and is raised here.
    The limits of reading are those of unround.jpeg.read, and an image read already takes
    none. A warning of the reading (a JPEG file's corrupt data, a PNG file's transparent
    colour that is not taken) is said as an UnroundWarning. A file that is not
    reconstructed raises UnroundError, and options out of their ranges too.
    """
    if isinstance(source, jpeg.Image):
        if max_pixels or max_scans or warnings_are_errors:
            message = "an image read already takes no limits of reading"
            raise ValueError(message)
        return solve(source, settings, observer=observer)
    library = _library()
    handle = _Settings(
        options(settings, max_pixels=max_pixels, max_scans=max_scans, warnings_are_errors=warnings_are_errors)
    )
    buffer = Path(source).read_bytes() if isinstance(source, (str, os.PathLike)) else bytes(source)

    def call(callback: object, result: ctypes._CArgObject, message: ctypes.Array[ctypes.c_char]) -> int:
        size = len(buffer)
        return int(library.unround_decode(buffer, size, handle.handle, callback, None, result, message, _MESSAGE_SIZE))

    return _reconstruct(call, observer)


def project(  # noqa: PLR0913 -- the picture, the file, the settings, and the limits of jpeg.read
    picture: npt.ArrayLike,
    source: bytes | bytearray | memoryview | str | os.PathLike[str],
    settings: Settings | None = None,
    *,
    max_pixels: int = 0,
    max_scans: int = 0,
    warnings_are_errors: bool = False,
) -> Decoded:
    """Measures a picture against a JPEG file's intervals, and projects it onto them (docs/MATH.md, 12).

    picture is of the file's size as the file stores it, before its EXIF orientation, in the
    units of its samples: (height, width) of a greyscale file, (height, width, 4) of the inks
    of a file in CMYK or YCCK, or (height, width, 3) of RGB of another file in colour, made
    elsewhere, by another decoder, say. Its canvas is made as an encoder makes a file's,
    and the settings' slack widens the intervals. The result is the projection, as a
    reconstruction without a solver (result is None), and its excess holds the picture's:
    how far each coefficient lay outside its interval, in steps; of a lossless file, whose
    components are clipped to the intervals of their samples, how far each sample lay
    outside, in levels. A picture of another size
    or of other channels, and options out of their ranges, raise UnroundError.
    """
    library = _library()
    samples, height, width, channels = _samples(picture)
    handle = _Settings(
        options(settings, max_pixels=max_pixels, max_scans=max_scans, warnings_are_errors=warnings_are_errors)
    )
    buffer = Path(source).read_bytes() if isinstance(source, (str, os.PathLike)) else bytes(source)
    pointer = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def call(_callback: object, result: ctypes._CArgObject, message: ctypes.Array[ctypes.c_char]) -> int:
        size = len(buffer)
        return int(
            library.unround_project(
                buffer, size, handle.handle, pointer, height, width, channels, result, message, _MESSAGE_SIZE
            )
        )

    projected = _reconstruct(call, None)
    del samples  # kept alive until the library has read them
    return projected


def solve(image: jpeg.Image, settings: Settings | None = None, *, observer: Observer | None = None) -> Decoded:
    """Reconstructs the components of an image as unround.jpeg.read gives them, or changed.

    What decode does with a file, it does with the image's size, color space, and each
    component's levels, quantization table and sampling factors.
    """
    library = _library()
    handle = _Settings(options(settings))
    count = len(image.components)
    if any(component.coefficients is None for component in image.components):
        message = "a lossless image has samples, not coefficients, to reconstruct"
        raise ValueError(message)
    levels = [np.ascontiguousarray(component.coefficients, dtype=np.int16) for component in image.components]
    raw = (_Component * max(count, 1))()
    for index, (component, values) in enumerate(zip(image.components, levels, strict=True)):
        expected = 4
        if values.ndim != expected or values.shape[2:] != (8, 8):
            message = f"the levels of component {index} are (rows, columns, 8, 8), not {values.shape}"
            raise ValueError(message)
        raw[index].levels = values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        raw[index].rows, raw[index].columns = int(values.shape[0]), int(values.shape[1])
        raw[index].h_samp_factor = int(component.h_samp_factor)
        raw[index].v_samp_factor = int(component.v_samp_factor)
        table = np.asarray(component.quant_table, dtype=np.uint16).reshape(_BLOCK_SIZE)
        raw[index].quant_table = (ctypes.c_uint16 * _BLOCK_SIZE)(*(int(step) for step in table))
    adobe = getattr(image, "adobe_transform", None)
    given = _Input(
        int(image.height),
        int(image.width),
        int(image.color_space),
        count,
        int(getattr(image, "precision", 8)),
        -1 if adobe is None else int(adobe),
        raw,
    )

    def call(callback: object, result: ctypes._CArgObject, message: ctypes.Array[ctypes.c_char]) -> int:
        pointer = ctypes.byref(given)
        return int(library.unround_solve(pointer, handle.handle, callback, None, result, message, _MESSAGE_SIZE))

    decoded = _reconstruct(call, observer)
    del levels  # kept alive until the library has read them
    return decoded


def _samples(picture: npt.ArrayLike) -> tuple[Array, int, int, int]:
    samples = np.ascontiguousarray(picture, dtype=np.float64)
    if samples.ndim == 2:  # noqa: PLR2004
        return samples, int(samples.shape[0]), int(samples.shape[1]), 1
    if samples.ndim == 3:  # noqa: PLR2004
        return samples, int(samples.shape[0]), int(samples.shape[1]), int(samples.shape[2])
    message = f"a picture is (height, width) or (height, width, channels), not {samples.shape}"
    raise ValueError(message)


def _written(name: str, picture: npt.ArrayLike, *arguments: object) -> bytes:
    """The file a writer of the library makes of the picture, with the arguments after its size; its
    warning, where it has one, as an UnroundWarning."""
    library = _library()
    samples, height, width, channels = _samples(picture)
    pointer = ctypes.POINTER(ctypes.c_uint8)()
    size = ctypes.c_uint64()
    message = ctypes.create_string_buffer(_MESSAGE_SIZE)
    doubles = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    status = getattr(library, name)(
        doubles, height, width, channels, *arguments, ctypes.byref(pointer), ctypes.byref(size), message, _MESSAGE_SIZE
    )
    text = message.value.decode("utf-8", "replace")
    if status != Status.OK:
        raise UnroundError(Status(status), text)
    try:
        data = ctypes.string_at(pointer, int(size.value))
    finally:
        library.unround_bytes_free(pointer, size)
    if text:
        warnings.warn(text, UnroundWarning, stacklevel=3)
    return data


def _profile(icc_profile: bytes | None) -> tuple[bytes | None, int]:
    return (None, 0) if icc_profile is None else (bytes(icc_profile), len(icc_profile))


def tiff_bytes(
    picture: npt.ArrayLike, *, ycbcr: bool = False, inks: bool = False, bits: int = 8, icc_profile: bytes | None = None
) -> bytes:
    """A TIFF of the picture's samples in binary64, bit for bit: (height, width), or (height, width, 1 to 4).

    With ycbcr, the three samples of a pixel are JFIF's Y, Cb and Cr of samples of bits bits, and the
    file says so; with inks, the four are C, M, Y and K. The ICC profile is embedded where it goes with
    the picture (jpeg.check_icc; of inks a profile of CMYK); otherwise it is left out, with an
    UnroundWarning.
    """
    photometric = 1 if ycbcr else 2 if inks else 0
    return _written("unround_tiff", picture, photometric, bits, *_profile(icc_profile))


_DITHERS: Final = {
    ("none", None): 0,
    ("blue-noise", None): 1,
    ("blue-noise", "apart"): 1,
    ("blue-noise", "together"): 2,
}


def _dither(dither: str, channels: str | None) -> int:
    """The interface's dither of the command line's --dither and --dither-channels (docs/CLI.md)."""
    found = _DITHERS.get((dither, channels))
    if found is None:
        message = f"the dither is blue-noise, with the channels apart or together, or none, not {dither}" + (
            "" if channels is None else f" with the channels {channels}"
        )
        raise ValueError(message)
    return found


def png_bytes(  # noqa: PLR0913 -- the picture, its bits and dither, zlib's level and the profile
    picture: npt.ArrayLike,
    *,
    bits: int = 8,
    sixteen: bool = False,
    dither: str = "blue-noise",
    dither_channels: str | None = None,
    compression: int | None = None,
    icc_profile: bytes | None = None,
) -> bytes:
    """A PNG file of the picture's samples, in the units of bits bits, written in 8 bits, or in 16, made as
    a PNM file's are (docs/CLI.md).

    dither is "blue-noise", the ordered dither of the blue-noise matrix, or "none", each sample rounded
    to the nearest level; dither_channels, for "blue-noise", is "apart" (None: the default) or
    "together" (docs/MATH.md, 10). compression is zlib's level, 0 to 9, or None for zlib's default; the
    ICC profile is written as tiff_bytes embeds it.
    """
    level = -1 if compression is None else compression
    if not -1 <= level <= 9:  # noqa: PLR2004
        message = f"zlib's level is 0 to 9, or None, not {compression}"
        raise ValueError(message)
    made = _dither(dither, dither_channels)
    return _written("unround_png", picture, bits, 1 if sixteen else 0, made, level, *_profile(icc_profile))


def pnm_bytes(
    picture: npt.ArrayLike,
    *,
    bits: int = 8,
    sixteen: bool = False,
    dither: str = "blue-noise",
    dither_channels: str | None = None,
) -> bytes:
    """A PNM file of the picture's samples, in the units of bits bits, written in 8 bits, or in 16, made as
    png_bytes says (docs/CLI.md)."""
    return _written("unround_pnm", picture, bits, 1 if sixteen else 0, _dither(dither, dither_channels))


def oriented(picture: npt.ArrayLike, orientation: int) -> Array:
    """The picture, (height, width) or (height, width, channels), turned upright as EXIF's orientation says.

    orientation is 1 to 8, or 0 where the file has none, which is 1; from 5 on, the rows become columns.
    Every sample of the result is one of the picture's, bit for bit.
    """
    library = _library()
    samples, height, width, channels = _samples(picture)
    if not -(2**31) <= orientation < 2**31:
        text = f"an EXIF orientation is 1 to 8, or 0 for none, not {orientation}"
        raise ValueError(text)
    turned = np.empty(samples.size, dtype=np.float64)
    rows, columns = ctypes.c_uint64(), ctypes.c_uint64()
    message = ctypes.create_string_buffer(_MESSAGE_SIZE)
    doubles = ctypes.POINTER(ctypes.c_double)
    status = library.unround_orient(
        samples.ctypes.data_as(doubles),
        height,
        width,
        channels,
        orientation,
        turned.ctypes.data_as(doubles),
        ctypes.byref(rows),
        ctypes.byref(columns),
        message,
        _MESSAGE_SIZE,
    )
    if status != Status.OK:
        raise UnroundError(Status(status), message.value.decode("utf-8", "replace"))
    shape = (int(rows.value), int(columns.value))
    return turned.reshape(shape if samples.ndim == 2 else (*shape, channels))  # noqa: PLR2004


def to_rgb(planes: npt.ArrayLike, bits: int = 8) -> Array:
    """JFIF's RGB, (height, width, 3), of Y, Cb and Cr planes, (3, height, width), of samples of bits bits,
    the chroma centred on 2^(bits - 1) (docs/MATH.md, 8)."""
    values = np.ascontiguousarray(planes, dtype=np.float64)
    if values.ndim != _CHANNELS or values.shape[0] != _CHANNELS:
        message = f"the planes are (3, height, width), not {values.shape}"
        raise ValueError(message)
    height, width = int(values.shape[1]), int(values.shape[2])
    picture = np.empty((height, width, _CHANNELS), dtype=np.float64)
    doubles = ctypes.POINTER(ctypes.c_double)
    status = _library().unround_to_rgb(
        values.ctypes.data_as(doubles), height, width, bits, picture.ctypes.data_as(doubles)
    )
    if status != Status.OK:
        raise UnroundError(Status(status), "the planes were not converted")
    return picture


def to_ycbcr(picture: npt.ArrayLike, bits: int = 8) -> Array:
    """JFIF's Y, Cb and Cr planes, (3, height, width), of an RGB picture, (height, width, 3), of samples
    of bits bits."""
    values = np.ascontiguousarray(picture, dtype=np.float64)
    if values.ndim != _CHANNELS or values.shape[2] != _CHANNELS:
        message = f"the picture is (height, width, 3), not {values.shape}"
        raise ValueError(message)
    height, width = int(values.shape[0]), int(values.shape[1])
    planes = np.empty((_CHANNELS, height, width), dtype=np.float64)
    doubles = ctypes.POINTER(ctypes.c_double)
    status = _library().unround_to_ycbcr(
        values.ctypes.data_as(doubles), height, width, bits, planes.ctypes.data_as(doubles)
    )
    if status != Status.OK:
        raise UnroundError(Status(status), "the picture was not converted")
    return planes


def main(arguments: Sequence[str] | None = None) -> int:
    """The command line (docs/CLI.md) on the arguments, or the process's where None: its exit status."""
    given = [argument.encode("utf-8") for argument in (sys.argv[1:] if arguments is None else arguments)]
    array = (ctypes.c_char_p * max(len(given), 1))(*given)
    return int(_library().unround_main(len(given), array))
