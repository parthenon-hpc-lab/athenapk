# Compiler warnings for a project that depends on Kokkos.
#
# Based on the list Kokkos uses for itself (cmake/kokkos_arch.cmake,
# develop @ 7d66f330).
#
# Usage, after find_package(Kokkos) or add_subdirectory(kokkos):
#
#   include(cmake/ProjectWarnings.cmake)
#   target_link_libraries(my_target PRIVATE Kokkos::kokkos)
#   project_set_warnings(my_target)
#
# Configure with -DAthenaPK_WARNINGS_AS_ERRORS=ON in CI.

include_guard(GLOBAL)

option(AthenaPK_ENABLE_WARNINGS "Enable the project's compiler warnings" ON)
option(AthenaPK_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(project_set_warnings target)
  if(NOT AthenaPK_ENABLE_WARNINGS)
    return()
  endif()

  # Same as COMMON_WARNINGS in Kokkos
  set(common
      -Wall
      -Wextra
      -Wextra-semi
      -Wunused-parameter
      -Wshadow
      -pedantic
      -Wsign-compare
      -Wtype-limits
      -Wuninitialized
      -Wsuggest-override
  )

  # nvcc_wrapper reports itself to CMake as its host compiler, so look at the
  # compiler Kokkos was built with as well. Kokkos_CXX_COMPILER_ID is not visible here
  # when Kokkos is built as part of Parthenon (subdirectory scope), so also check for the
  # combination of Cuda and g++, which implies a redirect to nvcc_wrapper.
  set(uses_nvcc OFF)
  if(Kokkos_CXX_COMPILER_ID STREQUAL "NVIDIA" OR CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper"
     OR (Kokkos_ENABLE_CUDA AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
    set(uses_nvcc ON)
  endif()

  set(flags "")
  set(werror "")
  if(uses_nvcc)
    # nvcc raises internal warnings about extra semicolons
    list(REMOVE_ITEM common -Wextra-semi)
    set(flags ${common} -Wempty-body -Wignored-qualifiers)
    set(werror -Werror)
    # Only nvcc_wrapper understands this one. When Kokkos redirects g++ to
    # nvcc_wrapper behind the scenes, targets without Kokkos still use plain g++.
    if(CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper")
      list(APPEND werror -Werror=all-warnings)
    endif()
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(flags ${common} -Wempty-body -Wignored-qualifiers -Wimplicit-fallthrough)
    set(werror -Werror)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
    # Clang, AppleClang, ROCm/hipcc and icpx
    set(flags ${common} -Wimplicit-fallthrough)
    set(werror -Werror)
  else()
    # Includes NVHPC, for which Kokkos sets no warnings either
    message(STATUS "project_set_warnings: no warnings defined for ${CMAKE_CXX_COMPILER_ID}")
    return()
  endif()

  if(AthenaPK_WARNINGS_AS_ERRORS)
    list(APPEND flags ${werror})
  endif()

  # PRIVATE: do not impose these flags on whoever links to the target.
  # CXX only: other languages (C, Fortran, CUDA) do not accept all of them.
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${flags}>")
endfunction()

