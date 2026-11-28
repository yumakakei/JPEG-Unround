# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
# libjpeg-turbo, from its source that the build of the tools fetches into
# third_party/src/libjpeg-turbo (UNROUND_LIBJPEG_SOURCE), as the static library
# unround::libjpeg that jpeg2png and jpegqs read JPEG files with, and its
# command-line tools, cjpeg, djpeg and jpegtran, which make the test data. Its
# build refuses to be a subdirectory of another, so it is built as a project of
# its own (ExternalProject) with what cmake/External.cmake gives every such
# library, and installed into the build directory, from which the imported
# target takes the library and the headers. What is chosen for it besides:
#
#   - Static only, with the C runtime of this build on Windows: the DLL of its
#     release build (WITH_CRT_DLL, which libjpeg-turbo would otherwise leave off).
#   - No SIMD: the SIMD code needs NASM on x86-64, which the toolchain does not
#     have.
#   - No TurboJPEG API and no regression tests; arithmetic coding both ways.

include(ExternalProject)
include(External)

if(NOT EXISTS "${UNROUND_LIBJPEG_SOURCE}/CMakeLists.txt")
  message(FATAL_ERROR "${UNROUND_LIBJPEG_SOURCE} holds no source of libjpeg-turbo.")
endif()

set(UNROUND_LIBJPEG_PREFIX "${CMAKE_BINARY_DIR}/libjpeg-turbo")
set(UNROUND_LIBJPEG_INSTALL "${UNROUND_LIBJPEG_PREFIX}/install")
if(CMAKE_C_SIMULATE_ID STREQUAL "MSVC")
  set(UNROUND_LIBJPEG_LIBRARY "${UNROUND_LIBJPEG_INSTALL}/lib/jpeg-static.lib")
else()
  set(UNROUND_LIBJPEG_LIBRARY "${UNROUND_LIBJPEG_INSTALL}/lib/libjpeg.a")
endif()
set(UNROUND_CJPEG "${UNROUND_LIBJPEG_INSTALL}/bin/cjpeg${CMAKE_EXECUTABLE_SUFFIX}")
set(UNROUND_DJPEG "${UNROUND_LIBJPEG_INSTALL}/bin/djpeg${CMAKE_EXECUTABLE_SUFFIX}")
set(UNROUND_JPEGTRAN "${UNROUND_LIBJPEG_INSTALL}/bin/jpegtran${CMAKE_EXECUTABLE_SUFFIX}")

unround_external_cache_args(UNROUND_LIBJPEG_CACHE_ARGS "${UNROUND_LIBJPEG_INSTALL}")
list(APPEND UNROUND_LIBJPEG_CACHE_ARGS
  "-DENABLE_SHARED:BOOL=OFF"
  "-DENABLE_STATIC:BOOL=ON"
  "-DWITH_CRT_DLL:BOOL=ON"
  "-DWITH_SIMD:BOOL=OFF"
  "-DWITH_TURBOJPEG:BOOL=OFF"
  "-DWITH_TOOLS:BOOL=ON"
  "-DWITH_TESTS:BOOL=OFF"
  "-DWITH_FUZZ:BOOL=OFF"
  "-DWITH_ARITH_DEC:BOOL=ON"
  "-DWITH_ARITH_ENC:BOOL=ON")

ExternalProject_Add(libjpeg-turbo
  SOURCE_DIR "${UNROUND_LIBJPEG_SOURCE}"
  PREFIX "${UNROUND_LIBJPEG_PREFIX}"
  INSTALL_DIR "${UNROUND_LIBJPEG_INSTALL}"
  CMAKE_CACHE_ARGS ${UNROUND_LIBJPEG_CACHE_ARGS}
  BUILD_BYPRODUCTS "${UNROUND_LIBJPEG_LIBRARY}" "${UNROUND_CJPEG}" "${UNROUND_DJPEG}" "${UNROUND_JPEGTRAN}"
  LOG_CONFIGURE ON
  LOG_BUILD ON
  LOG_INSTALL ON
  LOG_OUTPUT_ON_FAILURE ON)

# An imported target's include directory has to exist when the build is
# generated, before the sub-build has installed anything into it.
file(MAKE_DIRECTORY "${UNROUND_LIBJPEG_INSTALL}/include")
add_library(unround_libjpeg STATIC IMPORTED GLOBAL)
set_target_properties(unround_libjpeg PROPERTIES
  IMPORTED_LOCATION "${UNROUND_LIBJPEG_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${UNROUND_LIBJPEG_INSTALL}/include")
add_dependencies(unround_libjpeg libjpeg-turbo)
add_library(unround::libjpeg ALIAS unround_libjpeg)
