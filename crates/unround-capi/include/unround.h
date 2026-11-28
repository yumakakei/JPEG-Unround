// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).
//
// The C interface of JPEG-Unround: the reference implementation (Rust) as a
// library for any language that calls C. The Python package calls it through
// ctypes.
//
// Settings are made from options by the names of the command line
// (docs/CLI.md), as strings. A file in memory -- a JPEG file, or a PNG file within
// the intervals of its rounded samples (docs/MATH.md, 11) -- or components given as
// arrays, are reconstructed into a result, whose arrays stay valid until the
// result is freed; an observer can follow the solver's records and stop it. A
// picture made elsewhere is measured against a JPEG file's intervals and projected
// onto them.
// The writers of TIFF, PNG and PNM, the turning of a picture upright, JFIF's
// conversion, the command line itself, and the reading of a JPEG file as its
// quantized coefficients, or its samples where it is lossless, are here too.
//
// Every function that computes returns a status, and says what went wrong in a
// message buffer that the caller gives (NUL-terminated, cut at a character's
// boundary where it is too short; a null buffer is allowed). No error of the
// implementation crosses this interface as anything but a status. Different
// settings and results can be used on different threads at once, and one can be
// read by several.
//
// The structures are laid out with fixed-width fields only, so that ctypes can
// mirror them; UNROUND_ABI_VERSION changes whenever their layout, or a function's
// declaration, does.
#ifndef UNROUND_H
#define UNROUND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UNROUND_ABI_VERSION 7

// What a function of the interface reports.
typedef enum unround_status : int32_t {
  UNROUND_OK = 0,
  UNROUND_ERROR_ARGUMENT = 1,     // a null pointer where one is needed, or a size that does not fit
  UNROUND_ERROR_READ = 2,         // a file that could not be read, or would not
  UNROUND_ERROR_UNSUPPORTED = 3,  // a file whose layout JPEG-Unround does not take
  UNROUND_ERROR_OPTIONS = 4,      // options, or arrays, out of their ranges
  UNROUND_ERROR_IO = 5,           // a file that could not be written or read
  UNROUND_ERROR_INTERNAL = 6,     // an error of JPEG-Unround itself
} unround_status;

int32_t unround_abi_version(void);

// The version of JPEG-Unround and the implementation: static storage.
const char* unround_version(void);

// ---------------------------------------------------------------------------
// Settings

typedef struct unround_settings unround_settings;

// Settings from count options, each a NUL-terminated UTF-8 string, as the command
// line takes them without its files and its options of the output: "--mu",
// "0.01", "--method=tv". Null where they are refused, with every refusal in the
// message.
unround_settings* unround_settings_new(size_t count, const char* const* options, char* message, size_t message_size);
void unround_settings_free(unround_settings* settings);

// Writes the options that give the settings, as unround_settings_new takes them,
// into buffer: "--name=value" or "--flag" one after another, a space between, each
// number as the shortest decimal that reads back as the same double;
// NUL-terminated, and cut where the buffer is too short. Returns the length of the
// whole text, without the NUL; 0 for null settings.
size_t unround_settings_options(const unround_settings* settings, char* buffer, size_t size);

// ---------------------------------------------------------------------------
// Reconstruction

// A record of the solver, as an observer sees it: the iteration, its gap per
// sample (what the tolerance is compared with), the primal and dual values, and
// the canvas of channels x height x width samples, valid for the length of the
// call.
typedef struct unround_record {
  uint64_t iteration;
  double gap;
  double primal;
  double dual;
  uint64_t channels;
  uint64_t height;
  uint64_t width;
  const double* canvas;
} unround_record;

// Called with each record after the first; a nonzero return stops the solver.
typedef int32_t (*unround_observer)(void* user, const unround_record* record);

// A component given as arrays: rows x columns blocks of 64 levels in natural
// order, block rows from the top.
typedef struct unround_component {
  const int16_t* levels;
  uint32_t rows;
  uint32_t columns;
  int32_t h_samp_factor;
  int32_t v_samp_factor;
  uint16_t quant_table[64];  // natural order
} unround_component;

// Components given as arrays: the picture's size, its color space
// (unround_jpeg_color_space: grey, YCbCr, RGB, CMYK or YCCK), count components, the
// bits of their samples (8 or 12), and the transform flag of the file's Adobe segment
// (0 to 2, or -1 where it has none: a file of four components with one holds the
// complements of its inks).
typedef struct unround_input {
  uint32_t height;
  uint32_t width;
  int32_t color_space;
  uint32_t count;
  uint32_t bits;
  int32_t adobe_transform;
  const unround_component* components;
} unround_input;

typedef struct unround_result unround_result;

// The format of a result's file (unround_result_format).
typedef enum unround_format : int32_t {
  UNROUND_FORMAT_JPEG = 1,  // a JPEG file, or components given as arrays
  UNROUND_FORMAT_PNG = 2,       // a PNG file, reconstructed within the intervals of its rounded samples
  UNROUND_FORMAT_LOSSLESS = 3,  // a lossless JPEG file, reconstructed likewise
} unround_format;

// Reconstructs a file of size bytes at data into *result, which unround_result_free
// frees: a PNG file, known by its signature, within the intervals of its rounded
// samples, by TV or TGV with --mu and --slack alone of the data term (docs/CLI.md),
// its colours together and its alpha alone; a lossless JPEG file likewise, its
// components together; any other file as a JPEG file of the DCT. observer,
// where it is not null, is called with user and each record after the first -- of a
// PNG file with alpha, the colours' and then the alpha's.
unround_status unround_decode(const uint8_t* data, size_t size, const unround_settings* settings,
                              unround_observer observer, void* user, unround_result** result, char* message,
                              size_t message_size);

// Reconstructs components given as arrays, as unround_decode does a file.
unround_status unround_solve(const unround_input* input, const unround_settings* settings, unround_observer observer,
                             void* user, unround_result** result, char* message, size_t message_size);

// Measures a picture against a JPEG file's intervals, with the settings' slack, and
// projects it onto them (docs/MATH.md, 12), into *result, which unround_result_free
// frees. The picture, height x width x channels binary64 samples interleaved in the
// units of the file's samples, is of the file's size as the file stores it, before its
// EXIF orientation: greyscale, of a file in CMYK or YCCK its inks, or of another file
// in colour RGB. Of a lossless file, its components are clipped to the intervals of
// its samples (a result of UNROUND_FORMAT_LOSSLESS). The result is the projection, as
// a reconstruction without a solver, and holds the picture's excess
// (unround_result_excess).
unround_status unround_project(const uint8_t* data, size_t size, const unround_settings* settings,
                               const double* picture, uint64_t height, uint64_t width, uint64_t channels,
                               unround_result** result, char* message, size_t message_size);

void unround_result_free(unround_result* result);

// The picture: height x width x channels binary64 samples, interleaved, in the units
// of the file's samples, 0 to 2^bits - 1 (unround_result_bits): greyscale, RGB, or of
// a file in CMYK or YCCK its inks, C, M, Y and K; of a PNG file with alpha the alpha
// last. The sizes are written where the pointers are not null.
const double* unround_result_picture(const unround_result* result, uint64_t* height, uint64_t* width,
                                     uint64_t* channels);

// The picture channel by channel: of a JPEG file, the canvas cut to the picture
// (the Y, Cb and Cr of a file in YCbCr); of a PNG file, its colours and its alpha.
const double* unround_result_planes(const unround_result* result, uint64_t* count);

// The file's color space (unround_jpeg_color_space); 0 for a null result.
int32_t unround_result_color_space(const unround_result* result);

// The whole canvas, channels x height x width, as the solver left it: of a PNG
// file, the planes, since nothing lies beyond its picture.
const double* unround_result_canvas(const unround_result* result, uint64_t* channels, uint64_t* height,
                                    uint64_t* width);

// The components of a JPEG file; a PNG file has none.
uint64_t unround_result_components(const unround_result* result);

// The coefficients of a component, each within its interval, 64 to a block;
// null for a component that is not there.
const double* unround_result_coefficients(const unround_result* result, uint64_t component, uint64_t* count);

// What the model of a component holds: which 0, 1 and 2 the lower and upper ends
// of the intervals and the centres of the data term, one for each coefficient;
// 3 and 4 the quantization steps and the weights of the data term, one for each
// frequency (64).
const double* unround_result_problem(const unround_result* result, uint64_t component, int32_t which, uint64_t* count);

// A component's block rows and columns, and the canvas's samples per sample of
// the component down and across.
unround_status unround_result_component(const unround_result* result, uint64_t component, uint64_t* rows,
                                        uint64_t* columns, uint64_t* down, uint64_t* across);

// 1 where a solver made the result, with its iterations and why it stopped (1 a
// tolerance, 2 the most iterations, 3 the observer, 4 a subgradient of 0); 0 for
// the decoder of the centres. Of a PNG file, the solver of its colours.
int32_t unround_result_solver(const unround_result* result, uint64_t* iterations, int32_t* stop);

// The iterations of the solver's records.
const uint64_t* unround_result_record_iterations(const unround_result* result, uint64_t* count);

// A value of every record: which 0 the solver's seconds, 1 the primal value, 2 the
// dual value, 3 TGV's scaling of the dual, 4 TGV's partial gap (NaN where not
// taken).
const double* unround_result_record_values(const unround_result* result, int32_t which, uint64_t* count);

// 1 where the result has an alpha reconstructed alone (a PNG file's), with its
// solver's iterations and stop as unround_result_solver says them, and its records
// as unround_result_record_iterations and unround_result_record_values give them; 0
// and null otherwise.
int32_t unround_result_alpha_solver(const unround_result* result, uint64_t* iterations, int32_t* stop);
const uint64_t* unround_result_alpha_record_iterations(const unround_result* result, uint64_t* count);
const double* unround_result_alpha_record_values(const unround_result* result, int32_t which, uint64_t* count);

// The file's ICC profile, or null; and its EXIF orientation, 1 to 8, or 0 (a PNG
// file's is 0).
const uint8_t* unround_result_icc_profile(const unround_result* result, uint64_t* size);
int32_t unround_result_exif_orientation(const unround_result* result);

// The file's format (unround_format), and the bits of its samples, whose units the
// picture is in: a PNG file's 1 to 16, a JPEG file's 8 or 12 of the DCT and 2 to 16
// lossless. 0 for a null result.
int32_t unround_result_format(const unround_result* result);
int32_t unround_result_bits(const unround_result* result);

// The first warning of the file's reading, NUL-terminated, valid while the result
// lives: a corrupt-data warning of a JPEG file, or a PNG file's transparent colour
// that is not taken; an empty string where there was none. Null for a null result.
const char* unround_result_warning(const unround_result* result);

// How far each coefficient of a component of the picture given to unround_project lay
// outside its interval, in steps (0 within it), count of them, 64 to a block in
// natural order; of a lossless file, how far each sample of the component lay outside,
// in levels, row by row; null for the result of a reconstruction, or a component that
// is not there.
const double* unround_result_excess(const unround_result* result, uint64_t component, uint64_t* count);

// ---------------------------------------------------------------------------
// Output and conversion

// What the samples of a TIFF's pixel are (unround_tiff).
typedef enum unround_photometric : int32_t {
  UNROUND_PHOTOMETRIC_PLAIN = 0,  // grey or RGB, and with 2 or 4 samples the alpha last
  UNROUND_PHOTOMETRIC_YCBCR = 1,  // JFIF's Y, Cb and Cr of samples of bits bits
  UNROUND_PHOTOMETRIC_INKS = 2,   // the inks C, M, Y and K
} unround_photometric;

// The bytes of a TIFF of binary64 samples, height x width x channels (1 to 4
// interleaved), exactly as they are, of what photometric says, which the file
// declares: of UNROUND_PHOTOMETRIC_YCBCR with the full range of bits bits, which it
// takes for nothing else. The ICC profile of icc_size bytes at icc (none where icc is
// null) is embedded where it goes with the picture (unround_check_icc; of inks a
// profile of CMYK); where it does not, it is left out, and on success the message
// says why (it holds that warning, or an empty string). unround_bytes_free frees the
// bytes.
unround_status unround_tiff(const double* samples, uint64_t height, uint64_t width, uint64_t channels,
                            int32_t photometric, int32_t bits, const uint8_t* icc, uint64_t icc_size, uint8_t** bytes,
                            uint64_t* size, char* message, size_t message_size);

// How the samples of PNG and PNM are made (docs/MATH.md, 10): each rounded to the
// nearest level, halves away from 0; or by the ordered dither of the blue-noise
// matrix, the channels of a pixel shifted apart (the command line's default), or
// together.
typedef enum unround_dither : int32_t {
  UNROUND_DITHER_NONE = 0,
  UNROUND_DITHER_BLUE_NOISE = 1,
  UNROUND_DITHER_BLUE_NOISE_TOGETHER = 2,
} unround_dither;

// The bytes of a PNG file of height x width x channels samples (1 to 4: grey or RGB,
// and with 2 or 4 the alpha last) in the units of samples of bits bits, 0 to
// 2^bits - 1, written in 8 bits, or with sixteen nonzero in 16, made as dither says
// (docs/CLI.md), compressed at zlib's level compression, 0 to 9, or -1 for zlib's
// default; with the ICC profile as unround_tiff takes it.
unround_status unround_png(const double* samples, uint64_t height, uint64_t width, uint64_t channels, int32_t bits,
                           int32_t sixteen, int32_t dither, int32_t compression, const uint8_t* icc, uint64_t icc_size,
                           uint8_t** bytes, uint64_t* size, char* message, size_t message_size);

// The bytes of a PNM file of samples of bits bits, written in 8 bits, or with sixteen
// nonzero in 16, made as dither says (docs/CLI.md).
unround_status unround_pnm(const double* samples, uint64_t height, uint64_t width, uint64_t channels, int32_t bits,
                           int32_t sixteen, int32_t dither, uint8_t** bytes, uint64_t* size, char* message,
                           size_t message_size);

void unround_bytes_free(uint8_t* bytes, uint64_t size);

// The picture of height x width pixels of channels interleaved samples turned
// upright as EXIF's orientation says (1 to 8, or 0 for none), into turned, which
// holds as many doubles; its rows and columns into *turned_height and
// *turned_width where they are not null. The samples move bit for bit.
unround_status unround_orient(const double* samples, uint64_t height, uint64_t width, uint64_t channels,
                              int32_t orientation, double* turned, uint64_t* turned_height, uint64_t* turned_width,
                              char* message, size_t message_size);

// JFIF's RGB, height x width x 3 interleaved, of Y, Cb and Cr planes one after
// another, of samples of bits bits, the chroma centred on 2^(bits - 1); and back.
unround_status unround_to_rgb(const double* planes, uint64_t height, uint64_t width, int32_t bits, double* picture);
unround_status unround_to_ycbcr(const double* picture, uint64_t height, uint64_t width, int32_t bits, double* planes);

// The command line on count arguments, without the program's name: its exit
// status (docs/CLI.md).
int32_t unround_main(size_t count, const char* const* arguments);

// ---------------------------------------------------------------------------
// JPEG files read as their coefficients
//
// Every coding process of ITU-T T.81 but the hierarchical ones and lossless
// arithmetic coding: sequential and progressive DCT of 8 or 12 bits, Huffman- or
// arithmetic-coded, and lossless of 2 to 16 bits; any number of components. Damaged
// data is read as far as it goes, each place it does not a warning.

// What a reading reports.
typedef enum unround_jpeg_status : int32_t {
  UNROUND_JPEG_OK = 0,
  UNROUND_JPEG_ERROR_ARGUMENT = 1,     // a null pointer where one is needed
  UNROUND_JPEG_ERROR_DECODE = 2,       // data that is not a JPEG file, or not one that can be read
  UNROUND_JPEG_ERROR_UNSUPPORTED = 3,  // a process or a structure that is not read
  UNROUND_JPEG_ERROR_LIMIT = 4,        // a file that asks for more than the options allow
  UNROUND_JPEG_ERROR_MEMORY = 5,       // memory that could not be had
  UNROUND_JPEG_ERROR_INTERNAL = 6,     // an error of JPEG-Unround itself
} unround_jpeg_status;

// The color space of the components, as the file declares it or as the conventions
// of JFIF and Adobe take it to be.
typedef enum unround_jpeg_color_space : int32_t {
  UNROUND_JPEG_OTHER = 0,      // any other number of components
  UNROUND_JPEG_GRAYSCALE = 1,  // one component
  UNROUND_JPEG_YCBCR = 2,      // luma and two chroma differences
  UNROUND_JPEG_RGB = 3,        // three components without a transform
  UNROUND_JPEG_CMYK = 4,       // four inks without a transform
  UNROUND_JPEG_YCCK = 5,       // YCbCr of the complement of three inks, and black
} unround_jpeg_color_space;

// The coding process.
typedef enum unround_jpeg_process : int32_t {
  UNROUND_JPEG_SEQUENTIAL = 0,
  UNROUND_JPEG_PROGRESSIVE = 1,
  UNROUND_JPEG_LOSSLESS = 2,
} unround_jpeg_process;

// The limits of a reading; 0 means the default (1 << 28 pixels, which the
// components' coefficients or samples may then be four times; 500 scans).
typedef struct unround_jpeg_options {
  uint64_t max_pixels;
  int32_t max_scans;
  int32_t warnings_are_errors;  // nonzero: a warning fails the reading
} unround_jpeg_options;

// A component: its coefficients, height_in_blocks x width_in_blocks blocks of 64 in
// natural order, the dummy blocks that complete an MCU left out, and the table they
// were quantized with (that of its slot when its first scan began); or in the
// lossless process its samples, height x width, the point transform undone.
typedef struct unround_jpeg_component {
  int32_t id;
  int32_t h_samp_factor;
  int32_t v_samp_factor;
  int32_t quant_table_slot;
  uint32_t width;   // samples that cover the image: ceil(image width x h / max h)
  uint32_t height;  // lines: ceil(image height x v / max v)
  uint32_t width_in_blocks;   // ceil(width / 8); 0 in the lossless process
  uint32_t height_in_blocks;  // ceil(height / 8); 0 in the lossless process
  uint16_t quant_table[64];   // natural order; zeros in the lossless process
  int16_t* coefficients;      // null in the lossless process
  uint64_t coefficient_count;
  uint16_t* samples;  // the lossless process; null otherwise
  uint64_t sample_count;
  int32_t point_transform;
  int32_t reserved;
} unround_jpeg_component;

typedef struct unround_jpeg_image {
  uint32_t width;
  uint32_t height;
  int32_t precision;  // 8 or 12 for DCT, 2 to 16 lossless
  int32_t process;    // unround_jpeg_process
  int32_t arithmetic;
  int32_t color_space;  // unround_jpeg_color_space
  int32_t num_components;
  int32_t max_h_samp_factor;
  int32_t max_v_samp_factor;
  int32_t exif_orientation;  // 1 to 8, or 0
  int32_t warnings;
  int32_t adobe_transform;             // the first Adobe segment's transform flag, 0 to 2, or -1
  unround_jpeg_component* components;  // num_components of them
  uint8_t* icc_profile;                // null where there is none
  uint64_t icc_profile_size;
} unround_jpeg_image;

// Reads a JPEG file of size bytes at data into *image, which unround_jpeg_image_free
// frees; with the limits of options, the defaults where it is null. On success the
// message holds the first warning, or an empty string.
unround_jpeg_status unround_jpeg_read(const uint8_t* data, size_t size, const unround_jpeg_options* options,
                                      unround_jpeg_image* image, char* message, size_t message_size);

// Frees what unround_jpeg_read filled in, and empties the image; nothing for a null
// or empty one, so that an image may be freed twice.
void unround_jpeg_image_free(unround_jpeg_image* image);

// Whether an ICC profile goes with a picture of channels samples to a pixel (1 or 2
// grey, 3 or 4 RGB), as the writers of PNG and TIFF take it -- the checks libpng
// makes of an iCCP chunk's profile, which its reading drops where they fail: 1, or
// 0 with the reason in reason.
int32_t unround_check_icc(const uint8_t* profile, uint64_t size, int32_t channels, char* reason, size_t reason_size);

#ifdef __cplusplus
}
#endif

static_assert(sizeof(unround_record) == 64, "the layout of unround_record");
static_assert(offsetof(unround_record, canvas) == 56, "the layout of unround_record");
static_assert(sizeof(unround_component) == 152, "the layout of unround_component");
static_assert(offsetof(unround_component, rows) == 8, "the layout of unround_component");
static_assert(offsetof(unround_component, h_samp_factor) == 16, "the layout of unround_component");
static_assert(offsetof(unround_component, quant_table) == 24, "the layout of unround_component");
static_assert(sizeof(unround_input) == 32, "the layout of unround_input");
static_assert(offsetof(unround_input, color_space) == 8, "the layout of unround_input");
static_assert(offsetof(unround_input, bits) == 16, "the layout of unround_input");
static_assert(offsetof(unround_input, components) == 24, "the layout of unround_input");
static_assert(sizeof(unround_jpeg_options) == 16, "the layout of unround_jpeg_options");
static_assert(sizeof(unround_jpeg_component) == 200, "the layout of unround_jpeg_component");
static_assert(offsetof(unround_jpeg_component, coefficients) == 160, "the layout of unround_jpeg_component");
static_assert(sizeof(unround_jpeg_image) == 72, "the layout of unround_jpeg_image");
static_assert(offsetof(unround_jpeg_image, components) == 48, "the layout of unround_jpeg_image");

#endif
