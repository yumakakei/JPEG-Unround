# SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of JPEG-Unround. The SPDX lines name its copyright holder
# and its license, in the machine-readable form of the REUSE specification: the
# GNU General Public License, version 3 or any later version
# (LICENSES/GPL-3.0-or-later.txt).
#
# What a library of the tools compared against that is built as a project of
# its own (ExternalProject: cmake/Libjpeg.cmake) is given:
#
#   - This build's toolchain: its C compiler, archiver and ranlib, and LLD as the
#     linker of the programs that its configuration builds to test the compiler.
#   - Release.
#   - The C runtime of this build on Windows.
#   - On Apple's systems, the deployment target, the architectures and the SDK of
#     this build.
#   - An installation into INSTALL, from which imported targets take the library
#     and its headers.
#
# unround_external_cache_args(<variable> <install>) sets <variable> to those as
# the CMAKE_CACHE_ARGS of ExternalProject_Add.

function(unround_external_cache_args variable install)
  set(arguments
    "-DCMAKE_BUILD_TYPE:STRING=Release"
    "-DCMAKE_INSTALL_PREFIX:PATH=${install}"
    "-DCMAKE_INSTALL_LIBDIR:PATH=lib"
    "-DCMAKE_INSTALL_BINDIR:PATH=bin"
    "-DCMAKE_INSTALL_INCLUDEDIR:PATH=include"
    "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
    "-DCMAKE_AR:FILEPATH=${CMAKE_AR}"
    "-DCMAKE_RANLIB:FILEPATH=${CMAKE_RANLIB}"
    "-DCMAKE_C_COMPILER_AR:FILEPATH=${CMAKE_C_COMPILER_AR}"
    "-DCMAKE_C_COMPILER_RANLIB:FILEPATH=${CMAKE_C_COMPILER_RANLIB}"
    "-DCMAKE_LINKER_TYPE:STRING=LLD"
    "-DCMAKE_EXE_LINKER_FLAGS:STRING=-fuse-ld=lld"
    "-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=${CMAKE_MSVC_RUNTIME_LIBRARY}")
  if(APPLE)
    list(APPEND arguments
      "-DCMAKE_OSX_DEPLOYMENT_TARGET:STRING=${CMAKE_OSX_DEPLOYMENT_TARGET}"
      "-DCMAKE_OSX_ARCHITECTURES:STRING=${CMAKE_OSX_ARCHITECTURES}"
      "-DCMAKE_OSX_SYSROOT:PATH=${CMAKE_OSX_SYSROOT}")
  endif()
  set(${variable} "${arguments}" PARENT_SCOPE)
endfunction()
