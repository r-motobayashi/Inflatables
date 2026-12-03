# Use the dependency sources shipped by pack-source.sh on the Miyabi build.
# MeshFEM otherwise refreshes them on each new machine via ExternalProject.
function(download_project)
    cmake_parse_arguments(PACKED "" "PROJ;SOURCE_DIR" "" ${ARGN})
    if(NOT PACKED_PROJ OR NOT IS_DIRECTORY "${PACKED_SOURCE_DIR}")
        message(FATAL_ERROR "Missing source for ${PACKED_PROJ}: ${PACKED_SOURCE_DIR}")
    endif()
    message(STATUS "Using bundled ${PACKED_PROJ}: ${PACKED_SOURCE_DIR}")
endfunction()
