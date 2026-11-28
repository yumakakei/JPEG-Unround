<!--
SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
SPDX-License-Identifier: GPL-3.0-or-later

This file is part of JPEG-Unround. The SPDX lines name its copyright holder
and its license, in the machine-readable form of the REUSE specification: the
GNU General Public License, version 3 or any later version
(LICENSES/GPL-3.0-or-later.txt).
-->

# The command line of JPEG-Unround

```
unround [OPTIONS] INPUT [OUTPUT]
unround [OPTIONS] --project-only PICTURE INPUT [OUTPUT]
```

`unround` reads the JPEG file `INPUT`, reconstructs it within its quantization intervals (`docs/MATH.md`), and writes the result to `OUTPUT`. A PNG file is reconstructed alike within the intervals of its rounded samples (below, and `docs/MATH.md`, 11). With `--project-only`, a picture of `INPUT` made elsewhere is projected onto its intervals instead (below, and `docs/MATH.md`, 12). The options are those of the library, under the same names: the Rust crate, its C interface and the Python package take every one of them, and every value the model and the solvers use can be given. A value not given takes its default, which this document states; the defaults of the solvers are those of `docs/MATH.md`, 6.5. The Rust crate (`crates/jpeg-unround`) builds this program.

## Input and output

`INPUT` is a path, or `-` for standard input. `OUTPUT` is a path, or `-` for standard output; without it, the result goes next to `INPUT`, with its extension replaced by that of the format (`.tif` for TIFF). A file that exists is not overwritten unless `--overwrite` is given.

`--format FORMAT` chooses the format; without it, the extension of `OUTPUT` does (`.tif` and `.tiff` for TIFF, `.png` for PNG, `.pgm`, `.ppm` and `.pnm` for PNM), and without either, TIFF.

- `tiff`: the result in binary64, bit for bit: TIFF 6.0, little-endian, one strip, 64-bit IEEE floating-point samples, neither rounded nor clamped, in the units of the file's samples, 0 to `2^b - 1` of `b` bits (0 to 255 of 8 bits, 0 to 4095 of 12, 0 to 65535 of 16). A greyscale file gives one sample to a pixel, a colour one R, G and B, or with `--ycbcr` the Y, Cb and Cr of the solution, which the file declares (`PhotometricInterpretation` YCbCr, JFIF's coefficients, the full range of the samples' bits, no subsampling); a file in CMYK or YCCK gives its inks, C, M, Y and K, which the file declares (`PhotometricInterpretation` separated, `InkSet` CMYK). The ICC profile is embedded as `InterColorProfile` (34675).
- `png`: 8-bit or 16-bit samples, greyscale or RGB, not interlaced, made as PNM's are (below), with the ICC profile in an `iCCP` chunk named `ICC profile`. `--compression N` is zlib's level of the samples and of the profile, 0 (none) to 9 (the most); without it, zlib's default, 6. The file is written by the `png` crate, its rows filtered as its adaptive filtering chooses, and compressed by `miniz_oxide`. A profile that compresses into an `iCCP` chunk shorter than libpng's reading takes (92 bytes) is stored uncompressed instead, and a profile of more than 8000000 bytes, which libpng's readers leave out unless they allow more, is written with a warning.
- `pnm`: 8-bit or 16-bit samples, `P5` (greyscale) or `P6` (colour). The level of a sample `x` of `b` bits is that of `255 x / (2^b - 1)` with `--bits 8` (the default) and `65535 x / (2^b - 1)` with `--bits 16`, taken exactly, so that the top of the file's samples is white in both: of an 8-bit file the sample itself and 257 times it. The levels are dithered, or rounded, as `--dither` says, and clamped to 0–255 or 0–65535 (docs/MATH.md, 10). PNM holds no ICC profile: where the file has one, a warning says that it is not written.

`--bits` is for PNG and PNM, `--compression` for PNG, and `--ycbcr` for TIFF and colour files in YCbCr. The inks of a file in CMYK or YCCK are written as TIFF alone (status 2 otherwise): PNG and PNM hold no inks, and what colour they make is the ICC profile's to say.

### JPEG files as input

A JPEG file is read as its quantized DCT coefficients and the tables they were quantized with (the crate `unround-jpeg`): every coding process of ITU-T T.81 but the hierarchical ones and lossless arithmetic coding is read -- sequential and progressive DCT of 8 or 12 bits, Huffman- or arithmetic-coded, and lossless of 2 to 16 bits, of any number of components. A DCT file of 8 or 12 bits is reconstructed in the units of its samples, of one component (greyscale), three (YCbCr, or RGB) or four (CMYK, or YCCK where Adobe's segment says so; a file with Adobe's segment holds the complements of its inks, which the result undoes); the defaults of the model and of the solvers, stated for 8 bits, are scaled by `(2^b - 1) / 255` as their units say (docs/MATH.md, 4.1 and 6.5). A lossless file is a picture of rounded samples: it is reconstructed as a PNG file is (below), each level `u` of the point transform `Pt` standing for every value from `u - 1/2` to `u + 2^Pt - 1/2`, its components together, and its result made of them as a DCT file's is; one whose components differ in their sampling factors is refused, as is a file of another color space. Damaged data is read as far as it goes: an MCU that cannot be decoded is left as the scans before it left it, with the rest of its restart interval, and each such place is a warning, which `--warnings-are-errors` makes an error.

### PNG files as input

A PNG file (known by its signature, never by its name) is read as the levels it stores -- gray or RGB, with alpha or without, of 1 to 16 bits, interlaced or not -- and each sample is taken as standing for every value within half a level of its own, within 0 to `2^b - 1`, in the units of its own levels (docs/MATH.md, 11). Its colours are reconstructed as they are, not converted, by TGV (by default) or TV with the options of the method and of the primal-dual method, `--channel-weights` and `--channels` among them; its alpha, where it has one, alone, with the same method and weights. TGV is the method for smooth pictures: TV's least value within the intervals is terraced. A palette file is refused: its colours were chosen, not rounded.

Of the data term, a PNG file takes `--mu`, a number (by default 0: the least TGV or TV within the intervals; `rule` is JPEG's), and `--slack`, in levels (0 by default); the other options of the data term are refused. `--method` is `tv` or `tgv`, and `--ycbcr` is refused. By default the solvers stop at a gap per sample of 1e-4 (times the first-order weight and `(2^b - 1) / 255`, as with JPEG files), within 10000 iterations, and TGV's ratio of the steps is 0.3 times `((2^b - 1) / 255)^2` over `alpha1` squared (docs/MATH.md, 11); `--tolerance`, `--iterations` and `--step-ratio` set them, and the other options of the primal-dual method are taken as for JPEG files.

The result keeps the alpha: TIFF declares it (`ExtraSamples`, unassociated alpha, in the units of the other samples) and PNG holds it; PNM holds none, and a picture with alpha is not written as PNM (status 3). The file's iCCP profile goes into TIFF and PNG as a JPEG file's ICC profile does; a transparent colour of a tRNS chunk is not taken, with a warning. Rounded without a dither to the file's own 8 or 16 bits, and without `--slack`, the result gives back the file's levels; dithered (the default), or of more bits than the file's, it shows what lies between them. The report says `"input_format": "png"`, the file's `bits` and whether it has `alpha`, and for alpha its solver's iterations and stop (`alpha_solver`); of a lossless JPEG file, `"input_format": "jpeg"`, its `bits` and its `point_transform`.

### A picture made elsewhere

With `--project-only PICTURE`, nothing is solved: `PICTURE`, a picture of the JPEG file `INPUT` made elsewhere -- by another decoder, say -- is measured against `INPUT`'s intervals, and its projection onto them is the result: of the pictures whose coefficients lie within their intervals, the nearest to it (docs/MATH.md, 12). The intervals of a lossless file are those of its samples, and the projection clips each sample of the picture's components to its interval. `PICTURE` is a path, or `-` for standard input where `INPUT` is not.

`PICTURE` is a PNG file of `INPUT`'s size and channels: grey of a greyscale file (or RGB whose three channels are alike at every pixel), and RGB of a file in colour, without alpha; of 1 to 16 bits, level `v` of `b` bits the double nearest to `v (2^p - 1) / (2^b - 1)` in the units of `INPUT`'s samples of `p` bits. A file of inks (CMYK or YCCK), whose picture PNG cannot hold, is not projected onto. Its own ICC profile and the like are not read: its samples are taken as the file's colours. It is taken as turned as the result is (Orientation, below): upright by default, as `INPUT`'s EXIF orientation says, and as the file stores it with `--orientation keep`. A picture that `unround` wrote of the same file is taken as it was written; that of a decoder that writes the picture as stored, as most do, needs `--orientation keep`. A picture that is not read, or that is of another size or other channels, or with alpha, is not taken (status 1).

Of the settings, the projection takes `--slack`, whose intervals it projects onto, and the options of reading, of which `--max-pixels` holds for `PICTURE` too; the others are refused. The result is written as a reconstruction is: in the format, bits and dither asked for, turned as `--orientation` says, with `INPUT`'s ICC profile, and with `--ycbcr` as the Y, Cb and Cr of the projected canvas. The projection moves the samples beyond the picture as well, so that the result, extended again by its edges as an encoder extends it, need not lie within the intervals at the blocks that the picture covers in part (docs/MATH.md, 12); and rounded to 8 or 16 bits, it holds the rounding's error.

Standard error says for each component (but with `--quiet`, or where the result goes to standard output) how many of its coefficients lay outside their intervals, and by how many steps at most (of a lossless file, its samples, and levels). The report says `"method": "projection"`, the `picture`, the settings taken (`--slack` and those of reading), and for each component its `excess`: its `coefficients`, how many of them lay `outside` their intervals, and the `largest` excess, in steps (0 where none did); of a lossless file, its `samples` in their place, and the excess in levels.

### Dithering

The binary64 result loses what lies between the levels of 8 or 16 bits, and by default PNG and PNM samples are dithered: each goes to the level below or the level above, in proportions that keep the mean (docs/MATH.md, 10).

| Option | Values | Default | |
|---|---|---|---|
| `--dither` | `blue-noise`, `none` | `blue-noise` | An ordered dither by a blue-noise matrix, or each sample rounded to the nearest level, halves away from 0 |
| `--dither-channels` | `apart`, `together` | `apart` | Whether the channels of a pixel take thresholds of the matrix shifted apart, or the same |

Both are for PNG and PNM, and `--dither-channels` for `--dither blue-noise`.

### Orientation

`--orientation apply` (the default) turns the result upright as the file's EXIF orientation (the tag `Orientation`, 274, of its APP1 marker) says; `--orientation keep` writes the picture as the file stores it. A file without the tag, or with a value other than 1 to 8, is written as stored. Value `o` says where the stored picture's first row and first column are to be seen; pixel `(r, c)` of the result, of the stored picture `S` of `h` rows and `w` columns, is:

| `o` | First row, first column | Result | Size |
|---|---|---|---|
| 1 | top, left | `S[r][c]` | `h x w` |
| 2 | top, right | `S[r][w-1-c]` | `h x w` |
| 3 | bottom, right | `S[h-1-r][w-1-c]` | `h x w` |
| 4 | bottom, left | `S[h-1-r][c]` | `h x w` |
| 5 | left, top | `S[c][r]` | `w x h` |
| 6 | right, top | `S[h-1-c][r]` | `w x h` |
| 7 | right, bottom | `S[h-1-c][w-1-r]` | `w x h` |
| 8 | left, bottom | `S[c][w-1-r]` | `w x h` |

The pixels move and none changes: TIFF's samples are still the result's, bit for bit, and `--ycbcr` turns the Y, Cb and Cr alike. The orientation is applied to the result only; the reconstruction is of the picture as the file stores it.

### ICC profile

The file's ICC profile (its APP2 markers) goes into TIFF and PNG where it goes with the picture, as libpng takes the profile of an `iCCP` chunk when it reads one: at least 132 bytes, the length its header gives, a multiple of 4 from version 4 on, the signature `acsp`, its tags within it, a rendering intent below 0xFFFF, a class that is neither abstract (`abst`) nor a device link (`link`), the data colour space of the picture (`GRAY` for greyscale, `RGB ` for colour, and for the Y, Cb and Cr of `--ycbcr`, whose colours are those of the RGB that JFIF's conversion gives, as in the JPEG file), and XYZ or Lab as its connection space. A profile that fails is left out, with a warning that says why. `--no-icc` writes no profile.

Warnings go to standard error, after the file is written (not with `--quiet`), and into the report.

## The method and the model

| Option | Values | Default | |
|---|---|---|---|
| `--method` | `mmse`, `tv`, `tgv`, `subgradient` | `tgv` | The MMSE decoder (2.3; whatever `--centres` says), TV or TGV by the primal–dual method (5), or TV by the subgradient method (7; greyscale files only) |
| `--alpha` | > 0 | 1 | TV's weight (4.2) |
| `--alpha1` | > 0 | 1 | TGV's weight of the first-order term (4.3) |
| `--alpha0` | > 0 | 2 | TGV's weight of the second-order term |
| `--channel-weights` | > 0, one for each component | 1 each | `gamma` of each channel's differences (4.4) |
| `--channels` | `coupled`, `apart` | `coupled` | Whether the regularizer takes the channels together, pixel by pixel (4.4) |

## The data term

Each of these takes one value for every component, or a comma-separated list of one value for each (4.1, 4.4).

| Option | Values | Default | |
|---|---|---|---|
| `--mu` | ≥ 0, or `rule` | `rule` | The weight of the data term; `rule` makes it `mu-scale` times the mean of the component's 64 steps to the power `mu-power` |
| `--mu-scale` | ≥ 0 | 9 | The scale of the rule of `mu` |
| `--mu-power` | finite | 0.9 | The power of the rule of `mu` |
| `--mu-chroma` | ≥ 0 | 0.3 | The rule's scale in the chroma (Cb and Cr) of a file in YCbCr, a factor of `mu-scale`; a `mu` that is given is taken as it is |
| `--weight-power` | ≥ 0 | 2 | `p`: the weight of a coefficient is `mu / Q^p` |
| `--dc-weight` | ≥ 0 | 1 | The weight of DC, a factor of that of AC |
| `--centres` | `mmse`, `midpoint` | `midpoint` | The MMSE centres of the Laplace model (2.2), or the middles of the intervals |
| `--slack` | ≥ 0 | 0 | Widens every interval by that many steps on each side (1.2) |
| `--slack-cost` | ≥ 0 | 0 | What leaving the file's own interval costs, per step, within the slack |
| `--flat-weight` | ≥ 0 | 0.1 | The weights of a flat block's coefficients, a factor of the others' (4.1); 1 weighs every block alike |
| `--flat-levels` | 0 to 63 | 0 | The most AC levels that are not 0 in a flat block |
| `--flat-dc` | ≥ 0, or `any` | 1 | The most a flat block's DC level differs from those of the blocks above, below, left and right of it; `any`: no bound |

## The primal–dual method

| Option | Values | Default | |
|---|---|---|---|
| `--iterations` | ≥ 0 | TV 5000, TGV 10000; of a PNG file 10000 | The most iterations |
| `--tolerance` | ≥ 0 | TV `2e-4` times `alpha`, TGV `2e-3` times `alpha1`; of a picture of rounded samples `1e-4` times either; each times `ψ = (2^b - 1) / 255` | Stops where the duality gap per sample is at most this; 0 turns it off (6.4) |
| `--relative-tolerance` | ≥ 0 | 0 | Stops where the gap is at most this times the primal value; 0 turns it off |
| `--partial-tolerance` | ≥ 0 | 0 | TGV: stops where the partial gap per sample is at most this; needs `--partial-radius` |
| `--partial-radius` | ≥ 0 | none | TGV: the radius of the partial gap (6.3), which is then recorded |
| `--step-ratio` | > 0 | TV 10 over `alpha` squared, TGV 3 over `alpha1` squared; of a picture of rounded samples TGV 0.3 over `alpha1` squared; each times `ψ` squared | `tau / sigma` (5) |
| `--relaxation` | in (0, 2) | 1.9 | `rho` |
| `--step-product` | in (0, 1) | 0.99 | `sigma tau L^2` |
| `--norm-squared` | > 0 | TV 8, TGV `(17 + sqrt 33) / 2`, times the largest channel weight squared | `L^2`, a bound of the operator's norm squared |
| `--no-weight-scaling` | | | Keeps the defaults of the ratio and the tolerance as they are for a weight of 1 and samples of 8 bits (6.5) |
| `--record-every` | ≥ 0 | 10 | Iterations between records, where the gaps are taken and the tolerances checked; 0: only the last |
| `--free-radius` | ≥ 0 | `2^b - 1` | `R` of the box of free samples (6.6): 255 of 8 bits |
| `--threads` | ≥ 0 | 0 | The threads that take the canvas at once, each a part of its rows within which every block of every component lies whole; 0: as many as the processor runs at once. The result is the same, to the last bit, whatever their count |

## The subgradient method

| Option | Values | Default | |
|---|---|---|---|
| `--subgradient-iterations` | ≥ 0 | 50 | The iterations |
| `--subgradient-step` | > 0 | 0.5 | `eta` (7) |
| `--subgradient-decay` | ≥ 0 | 0.5 | `beta` |
| `--no-momentum` | | | Turns FISTA's extrapolation off |
| `--subgradient-record-every` | ≥ 0 | 1 | Iterations between records |

## Reading

| Option | Values | Default | |
|---|---|---|---|
| `--max-pixels` | ≥ 1 | 268435456 | The largest width times height a file may declare; the components' coefficients may then be at most four times as many values together |
| `--max-scans` | ≥ 1 | 500 | The most scans a file may have |
| `--warnings-are-errors` | | | A warning of damaged data fails the read |

## Reports

- `-v`, `--verbose`: each record on standard error: the iteration, the gap per sample, the primal and dual values, and the solver's seconds.
- `-q`, `--quiet`: nothing but errors.
- `--report PATH`: a JSON object with what was done: the version, the input, the size as the file stores it, the colour space, the `bits` of its samples, the file's EXIF orientation (`exif_orientation`, 0 where it has none), whether the result was turned (`oriented`), whether the output holds the ICC profile (`icc_profile`), how its samples were made (`dither`: `blue-noise` or `blue-noise-together`, `none` for rounding, or `null` for TIFF), the warnings of the writing (`warnings`), the method, the settings, the solver's iterations, why it stopped (`converged`, `iterations`, `observer`, `stationary`), and every record (`iterations`, `seconds`, `primal`, `dual`, `scaling`, `partial_gap`, the last two `null` where not taken); of a projection, in place of the solver's, the picture and its excess (above). `-` writes it to standard output.
- `--version`: the version and the implementation, and nothing else.
- `-h`, `--help`: the options.

## Builds

On x86-64 the program needs a processor with AVX2 and FMA (x86-64-v3): its iterations are vector code of four doubles, a product fused with the sum that takes it. A second build, for processors with AVX-512 (x86-64-v4), computes with vectors of eight; the two give the same results up to the last bits of what is computed in floating point (docs/MATH.md, Arithmetic). On AArch64 the vectors are NEON's, of two doubles.

## Syntax and exit status

An option takes its value as the next argument or after `=` (`--mu 0.01`, `--mu=0.01`). Numbers are decimal, as `0.5`, `2e-4` or `20000`. An option given twice, a value out of its range, or one that the method does not take (a partial gap for TV, say) is refused, with every such error named at once.

| Status | |
|---|---|
| 0 | The result is written. |
| 1 | The file is not read, or its layout is not taken (sampling factors that are not whole multiples, say); or `PICTURE` is not read, or not taken. |
| 2 | The command line is refused. |
| 3 | The result could not be written. |
