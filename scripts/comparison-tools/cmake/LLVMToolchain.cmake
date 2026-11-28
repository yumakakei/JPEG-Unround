# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
# Checks, when the build of the tools compared against is configured and so
# before anything is built, that the toolchain the build runs is LLVM's, and of
# one version: the C compiler, the LLD that Clang runs for -fuse-ld=lld, and the
# archivers. A tool that reports its version has to report the compiler's version
# exactly. When the environment variable UNROUND_LLVM_MAJOR is set, as ci/setup.sh
# sets it in CI, the compiler has to be of that major version; otherwise of 23 or
# later. scripts/comparison-tools.sh names the tools without a version, and this
# check decides what the build accepts.
#
# Each tool that passes is written to llvm-toolchain.txt in the build directory,
# a line of its part, its version and its program, separated by tabs.
#
# Included after project().

set(UNROUND_LLVM_VERSION "${CMAKE_C_COMPILER_VERSION}")
get_filename_component(UNROUND_LLVM_BIN "${CMAKE_C_COMPILER}" DIRECTORY)
file(REAL_PATH "${UNROUND_LLVM_BIN}" UNROUND_LLVM_BIN)

set(UNROUND_LLVM_TOOLCHAIN_FILE "${CMAKE_BINARY_DIR}/llvm-toolchain.txt")
file(WRITE "${UNROUND_LLVM_TOOLCHAIN_FILE}" "")

if(DEFINED ENV{UNROUND_LLVM_MAJOR})
  string(REGEX MATCH "^[0-9]+" UNROUND_LLVM_MAJOR "${UNROUND_LLVM_VERSION}")
  if(NOT UNROUND_LLVM_MAJOR STREQUAL "$ENV{UNROUND_LLVM_MAJOR}")
    message(FATAL_ERROR
      "The compiler is of LLVM ${UNROUND_LLVM_VERSION}, but UNROUND_LLVM_MAJOR asks for "
      "LLVM $ENV{UNROUND_LLVM_MAJOR}.")
  endif()
  message(STATUS "LLVM ${UNROUND_LLVM_MAJOR}, the major version that UNROUND_LLVM_MAJOR asks for")
elseif(UNROUND_LLVM_VERSION VERSION_LESS 23)
  message(FATAL_ERROR
    "The compiler is of LLVM ${UNROUND_LLVM_VERSION}; the tools are built with LLVM 23, or "
    "with the major version that the environment variable UNROUND_LLVM_MAJOR names.")
endif()

# Checks the program that plays a part of the toolchain: its file name has to
# match the pattern, and its version the compiler's version.
function(unround_check_llvm_tool part program pattern)
  if(NOT program)
    message(FATAL_ERROR "No program is set for the ${part}.")
  endif()
  if(NOT IS_ABSOLUTE "${program}")
    find_program(UNROUND_LLVM_TOOL_PATH NAMES "${program}" NO_CACHE)
    if(NOT UNROUND_LLVM_TOOL_PATH)
      message(FATAL_ERROR "The ${part}, ${program}, is not found.")
    endif()
    set(program "${UNROUND_LLVM_TOOL_PATH}")
  endif()

  get_filename_component(name "${program}" NAME)
  if(NOT name MATCHES "${pattern}")
    message(FATAL_ERROR "The ${part} is ${program}, which is not a tool of LLVM.")
  endif()

  execute_process(COMMAND "${program}" --version
    OUTPUT_VARIABLE output ERROR_VARIABLE output TIMEOUT 60)
  if(NOT output MATCHES "(clang version|LLVM version|LLD) ([0-9]+\\.[0-9]+\\.[0-9]+)")
    message(FATAL_ERROR "The ${part}, ${program}, does not say which version of LLVM it is:\n${output}")
  endif()
  set(version "${CMAKE_MATCH_2}")
  if(NOT version VERSION_EQUAL UNROUND_LLVM_VERSION)
    message(FATAL_ERROR
      "The ${part} is ${program}, of LLVM ${version}, but the compiler is of "
      "LLVM ${UNROUND_LLVM_VERSION}.")
  endif()
  message(STATUS "  ${part}: ${program} (${version})")
  file(APPEND "${UNROUND_LLVM_TOOLCHAIN_FILE}" "${part}\t${version}\t${program}\n")
endfunction()

message(STATUS "LLVM toolchain ${UNROUND_LLVM_VERSION}")
unround_check_llvm_tool("C compiler" "${CMAKE_C_COMPILER}" "^clang(-[0-9]+)?(\\.exe)?$")

# The LLD that Clang finds for -fuse-ld=lld: lld-link for Windows, ld64.lld for
# Apple's systems, ld.lld elsewhere.
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(UNROUND_LLD_NAME lld-link)
elseif(APPLE)
  set(UNROUND_LLD_NAME ld64.lld)
else()
  set(UNROUND_LLD_NAME ld.lld)
endif()
execute_process(COMMAND "${CMAKE_C_COMPILER}" "--print-prog-name=${UNROUND_LLD_NAME}"
  OUTPUT_VARIABLE UNROUND_LLD OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT IS_ABSOLUTE "${UNROUND_LLD}")
  message(FATAL_ERROR "Clang does not find ${UNROUND_LLD_NAME}, the LLD it runs for -fuse-ld=lld.")
endif()
unround_check_llvm_tool("linker" "${UNROUND_LLD}" "^(lld-link|ld64\\.lld|ld\\.lld)(-[0-9]+)?(\\.exe)?$")

foreach(UNROUND_LLVM_ARCHIVER IN ITEMS CMAKE_AR CMAKE_RANLIB CMAKE_C_COMPILER_AR CMAKE_C_COMPILER_RANLIB)
  unround_check_llvm_tool("${UNROUND_LLVM_ARCHIVER}" "${${UNROUND_LLVM_ARCHIVER}}"
    "^llvm-(ar|ranlib)(-[0-9]+)?(\\.exe)?$")
endforeach()
