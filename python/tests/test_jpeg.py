# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
"""Tests of the reading of JPEG files as Python reads it.

Files are written by Pillow (conda-forge's libjpeg-turbo) and read both through the
reference implementation and through jpeglib, which carries libjpeg builds of its own:
the coefficients, the quantization tables and the sampling factors have to agree
exactly. Then the metadata, the errors, threads, and arbitrary bytes.
"""

import ctypes
import io
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import jpeglib
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image as PILImage

from unround import jpeg, native


def picture(seed: int, height: int, width: int, channels: int) -> npt.NDArray[np.uint8]:
    """Waves, steps and noise: something between an illustration and a photograph."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    layers = []
    for channel in range(channels):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        value = 128.0 + 70.0 * np.sin(x / (9.0 + channel) + phase) * np.cos(y / 7.0)
        value += 60.0 * (((x // 13) + (y // 11)) % 3 == 0)
        value += rng.integers(-24, 25, size=(height, width))
        layers.append(np.clip(value, 0, 255))
    stacked = np.stack(layers, axis=-1).astype(np.uint8)
    return stacked[..., 0] if channels == 1 else stacked


def encode(pixels: npt.NDArray[np.uint8], **options: object) -> bytes:
    buffer = io.BytesIO()
    PILImage.fromarray(pixels).save(buffer, format="JPEG", **options)
    return buffer.getvalue()


def test_structures_have_the_c_layout() -> None:
    assert ctypes.sizeof(jpeg._Options) == 16
    assert ctypes.sizeof(jpeg._Component) == 200
    assert jpeg._Component.quant_table.offset == 32
    assert jpeg._Component.coefficients.offset == 160
    assert jpeg._Component.samples.offset == 176
    assert ctypes.sizeof(jpeg._Image) == 72
    assert jpeg._Image.components.offset == 48
    assert jpeg._Image.icc_profile.offset == 56
    assert int(native.library().unround_abi_version()) == native.ABI_VERSION


class Case(NamedTuple):
    """A file for Pillow to write. Its subsampling 0, 1 and 2 are 4:4:4, 4:2:2 and 4:2:0."""

    mode: str
    subsampling: int
    quality: int
    progressive: bool
    height: int
    width: int

    def __str__(self) -> str:
        coding = "progressive" if self.progressive else "sequential"
        return f"{self.mode}-{self.subsampling}-q{self.quality}-{coding}-{self.height}x{self.width}"


CASES = [
    Case(mode, subsampling, quality, progressive, height, width)
    for mode, subsampling in [("L", 0), ("RGB", 0), ("RGB", 1), ("RGB", 2)]
    for quality in (10, 50, 90)
    for progressive in (False, True)
    for height, width in [(1, 1), (8, 8), (21, 37), (48, 33)]
]


@pytest.mark.parametrize("case", CASES, ids=str)
def test_coefficients_match_jpeglib(tmp_path: Path, case: Case) -> None:
    channels = 1 if case.mode == "L" else 3
    seed = zlib.crc32(str(case).encode())
    data = encode(
        picture(seed, case.height, case.width, channels),
        quality=case.quality,
        subsampling=case.subsampling,
        progressive=case.progressive,
    )
    path = tmp_path / "file.jpg"
    path.write_bytes(data)

    ours = jpeg.read(data)
    theirs = jpeglib.read_dct(str(path))
    assert (ours.width, ours.height) == (theirs.width, theirs.height)
    assert ours.progressive == case.progressive == bool(theirs.progressive_mode)
    assert (ours.precision, ours.lossless, ours.arithmetic) == (8, False, False)
    assert ours.color_space == (jpeg.ColorSpace.GRAYSCALE if channels == 1 else jpeg.ColorSpace.YCBCR)
    assert ours.warnings == 0
    assert ours.warning == ""
    their_components = [theirs.Y] if channels == 1 else [theirs.Y, theirs.Cb, theirs.Cr]
    assert len(ours.components) == len(their_components)
    for component, coefficients, slot, (v, h) in zip(
        ours.components, their_components, theirs.quant_tbl_no, theirs.samp_factor, strict=True
    ):
        assert component.coefficients is not None
        assert component.quant_table is not None
        assert component.samples is None
        assert component.coefficients.dtype == np.int16
        np.testing.assert_array_equal(component.coefficients, coefficients)
        assert component.quant_table_slot == slot
        np.testing.assert_array_equal(component.quant_table, theirs.qt[slot])
        assert (component.h_samp_factor, component.v_samp_factor) == (h, v)
        assert component.height_in_blocks == -(-component.height // 8)
        assert component.width_in_blocks == -(-component.width // 8)


def owner(array: npt.NDArray[np.generic]) -> object:
    """The object at the end of an array's chain of bases: what holds its memory."""
    base: object = array
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return base


def test_arrays_are_copies_and_read_only() -> None:
    # The library's memory is freed before read() returns, so every array has to
    # hold memory of its own; a view of the library's would point at nothing.
    data = encode(picture(3, 16, 16, 3))
    component = jpeg.read(data).components[0]
    assert component.coefficients is not None
    assert component.quant_table is not None
    for array in (component.coefficients, component.quant_table):
        root = owner(array)
        assert isinstance(root, np.ndarray)
        assert root.flags.owndata
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_exif_orientation_and_icc_profile() -> None:
    exif = PILImage.Exif()
    exif[0x0112] = 6
    profile = bytes(np.random.default_rng(4).integers(0, 256, size=140_000, dtype=np.uint8))
    image = jpeg.read(encode(picture(5, 24, 32, 3), exif=exif.tobytes(), icc_profile=profile))
    assert image.exif_orientation == 6
    assert image.icc_profile == profile
    plain = jpeg.read(encode(picture(5, 24, 32, 3)))
    assert plain.exif_orientation == 0
    assert plain.icc_profile is None


def test_what_cannot_be_read_raises() -> None:
    with pytest.raises(jpeg.JpegError) as garbage:
        jpeg.read(b"this is not a JPEG file")
    assert garbage.value.kind is jpeg.ErrorKind.DECODE
    assert "not a JPEG file" in garbage.value.message
    with pytest.raises(jpeg.JpegError) as empty:
        jpeg.read(b"")
    assert empty.value.kind is jpeg.ErrorKind.DECODE

    data = encode(picture(6, 30, 40, 3))
    with pytest.raises(jpeg.JpegError) as limited:
        jpeg.read(data, max_pixels=30 * 40 - 1)
    assert limited.value.kind is jpeg.ErrorKind.LIMIT
    assert jpeg.read(data, max_pixels=30 * 40).width == 40

    progressive = encode(picture(7, 30, 40, 3), progressive=True)
    with pytest.raises(jpeg.JpegError) as scans:
        jpeg.read(progressive, max_scans=1)
    assert scans.value.kind is jpeg.ErrorKind.LIMIT


def test_a_cut_file_warns_or_fails() -> None:
    data = encode(picture(8, 64, 64, 3), quality=95)
    cut = data[: len(data) * 3 // 4]
    image = jpeg.read(cut)
    assert image.warnings > 0
    assert "ends" in image.warning
    with pytest.raises(jpeg.JpegError) as strict:
        jpeg.read(cut, warnings_are_errors=True)
    assert strict.value.kind is jpeg.ErrorKind.DECODE


def test_limits_are_checked_before_they_reach_the_library() -> None:
    data = encode(picture(9, 8, 8, 1))
    with pytest.raises(ValueError, match="max_pixels"):
        jpeg.read(data, max_pixels=-1)
    with pytest.raises(ValueError, match="max_pixels"):
        jpeg.read(data, max_pixels=2**64)
    with pytest.raises(ValueError, match="max_scans"):
        jpeg.read(data, max_scans=2**31)


def test_buffers_of_every_kind_are_read() -> None:
    data = encode(picture(10, 16, 24, 3))
    expected = jpeg.read(data).components[0].coefficients
    for buffer in (bytearray(data), memoryview(data)):
        np.testing.assert_array_equal(jpeg.read(buffer).components[0].coefficients, expected)


def test_threads_read_at_once() -> None:
    files = [encode(picture(11 + index, 40 + 8 * index, 56, 3), subsampling=index % 3) for index in range(4)]
    expected = [jpeg.read(data) for data in files]

    def read(index: int) -> bool:
        image = jpeg.read(files[index % len(files)])
        reference = expected[index % len(files)]
        return all(
            np.array_equal(ours.levels()[0], theirs.levels()[0])
            for ours, theirs in zip(image.components, reference.components, strict=True)
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(read, range(64)))


VALID = encode(picture(12, 24, 40, 3), quality=60, progressive=True)


# What a file can make the reading say: never a wrong argument or a lack of memory.
REFUSALS = {jpeg.ErrorKind.DECODE, jpeg.ErrorKind.UNSUPPORTED, jpeg.ErrorKind.LIMIT}


@given(st.binary(max_size=2048))
def test_any_bytes_give_an_image_or_an_error(data: bytes) -> None:
    kind = None
    try:
        image = jpeg.read(data, max_pixels=1 << 20)
    except jpeg.JpegError as error:
        kind = error.kind
    else:
        assert image.width * image.height <= 1 << 20
    assert kind is None or kind in REFUSALS


@given(st.lists(st.tuples(st.integers(0, len(VALID) - 1), st.integers(0, 255)), min_size=1, max_size=8))
def test_damaged_files_give_an_image_or_an_error(changes: list[tuple[int, int]]) -> None:
    data = bytearray(VALID)
    for position, value in changes:
        data[position] = value
    kind = None
    try:
        image = jpeg.read(data, max_pixels=1 << 20)
    except jpeg.JpegError as error:
        kind = error.kind
    else:
        for component in image.components:
            assert component.coefficients is not None
            assert component.coefficients.shape == (component.height_in_blocks, component.width_in_blocks, 8, 8)
    assert kind is None or kind in REFUSALS


def test_four_components_are_read_as_cmyk() -> None:
    buffer = io.BytesIO()
    PILImage.new("CMYK", (16, 16), (10, 20, 30, 40)).save(buffer, format="JPEG")
    image = jpeg.read(buffer.getvalue())
    assert image.color_space is jpeg.ColorSpace.CMYK
    assert len(image.components) == 4
    # Reconstructed as its inks, of four channels; Pillow's file has Adobe's segment, and so holds the
    # complements of its inks.
    assert image.adobe_transform is not None
    decoded = native.decode(buffer.getvalue())
    assert decoded.color_space is jpeg.ColorSpace.CMYK
    assert decoded.picture.shape == (16, 16, 4)
    np.testing.assert_allclose(decoded.picture, 255.0 - np.moveaxis(decoded.planes, 0, -1), rtol=0, atol=0)
