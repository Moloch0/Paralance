cmake_minimum_required(VERSION 3.26)

file(
    STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml"
    PARALANCE_VERSION_DECLARATION
    REGEX "^[ \t]*version[ \t]*="
    LIMIT_COUNT 1)
if(NOT PARALANCE_VERSION_DECLARATION)
    message(FATAL_ERROR "Paralance version is missing from pyproject.toml")
endif()
string(
    REGEX REPLACE
    "^[ \t]*version[ \t]*=[ \t]*['\"]([^'\"]+)['\"].*$"
    "\\1"
    PARALANCE_VERSION
    "${PARALANCE_VERSION_DECLARATION}")
if(PARALANCE_VERSION STREQUAL PARALANCE_VERSION_DECLARATION)
    message(FATAL_ERROR "Could not parse Paralance version from pyproject.toml")
endif()

project(Paralance VERSION "${PARALANCE_VERSION}" LANGUAGES CXX)

include(CMakePackageConfigHelpers)
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(PARALANCE_INSTALL_INCLUDEDIR "paralance/include")
set(PARALANCE_INSTALL_CMAKEDIR "Paralance/cmake")
set(PARALANCE_PROGRESS_INSTALL_CMAKEDIR "ParalanceProgress/cmake")
set(PARALANCE_OPENMP_INSTALL_CMAKEDIR "ParalanceOpenMP/cmake")

find_package(Threads REQUIRED)
find_package(OpenMP QUIET COMPONENTS CXX)
find_package(Indicators QUIET MODULE)

add_library(paralance INTERFACE)
add_library(Paralance::paralance ALIAS paralance)
target_compile_features(paralance INTERFACE cxx_std_20)
target_link_libraries(paralance INTERFACE Threads::Threads)
target_include_directories(
    paralance
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARALANCE_INSTALL_INCLUDEDIR}>)
set_target_properties(paralance PROPERTIES EXPORT_NAME paralance)

if(Indicators_FOUND)
    add_library(paralance_progress INTERFACE)
    add_library(Paralance::progress ALIAS paralance_progress)
    target_compile_features(paralance_progress INTERFACE cxx_std_20)
    target_link_libraries(
        paralance_progress
        INTERFACE Paralance::paralance Indicators::Indicators)
    target_include_directories(
        paralance_progress
        INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
endif()

if(OpenMP_CXX_FOUND)
    add_library(paralance_openmp INTERFACE)
    add_library(Paralance::openmp ALIAS paralance_openmp)
    target_compile_features(paralance_openmp INTERFACE cxx_std_20)
    target_link_libraries(
        paralance_openmp
        INTERFACE Paralance::paralance OpenMP::OpenMP_CXX)
endif()

install(
    TARGETS paralance
    EXPORT ParalanceTargets
    COMPONENT development)
install(
    DIRECTORY include/paralance
    DESTINATION ${PARALANCE_INSTALL_INCLUDEDIR}
    COMPONENT development)
install(
    EXPORT ParalanceTargets
    FILE ParalanceTargets.cmake
    NAMESPACE Paralance::
    DESTINATION ${PARALANCE_INSTALL_CMAKEDIR}
    COMPONENT development)

configure_package_config_file(
    cmake/ParalanceConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceConfig.cmake
    INSTALL_DESTINATION ${PARALANCE_INSTALL_CMAKEDIR})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceConfigVersion.cmake
    VERSION ${PARALANCE_VERSION}
    COMPATIBILITY SameMinorVersion)
install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceConfigVersion.cmake
    DESTINATION ${PARALANCE_INSTALL_CMAKEDIR}
    COMPONENT development)

configure_package_config_file(
    cmake/ParalanceProgressConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceProgressConfig.cmake
    INSTALL_DESTINATION ${PARALANCE_PROGRESS_INSTALL_CMAKEDIR})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceProgressConfigVersion.cmake
    VERSION ${PARALANCE_VERSION}
    COMPATIBILITY SameMinorVersion)
install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceProgressConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceProgressConfigVersion.cmake
        cmake/FindIndicators.cmake
    DESTINATION ${PARALANCE_PROGRESS_INSTALL_CMAKEDIR}
    COMPONENT development)

configure_package_config_file(
    cmake/ParalanceOpenMPConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceOpenMPConfig.cmake
    INSTALL_DESTINATION ${PARALANCE_OPENMP_INSTALL_CMAKEDIR})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ParalanceOpenMPConfigVersion.cmake
    VERSION ${PARALANCE_VERSION}
    COMPATIBILITY SameMinorVersion)
install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceOpenMPConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ParalanceOpenMPConfigVersion.cmake
    DESTINATION ${PARALANCE_OPENMP_INSTALL_CMAKEDIR}
    COMPONENT development)
