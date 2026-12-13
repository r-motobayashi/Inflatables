#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
prefix=${CONDA_PREFIX:?Activate the Miyabi conda environment first}
if [[ $prefix != "$PWD/.venv" ]]; then
    printf 'Activate this checkout’s environment: %s/.venv\n' "$PWD" >&2
    exit 2
fi
export PYTHON_EXECUTABLE="$prefix/bin/python"

# Miyabi's oneAPI headers can shadow the TBB bundled with MeshFEM.
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

cmake -S . -B build-miyabi -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_MODULE_PATH="$PWD/hpc/miyabi/cmake" \
    -DMESHFEM_WITH_OFFSCREEN_RENDER=OFF \
    -DINFLATABLES_BUILD_MESH_PLANE_CUT=OFF

cmake --build build-miyabi --parallel "${BUILD_JOBS:-2}" --target \
    mesh sparse_matrices _parallelism _benchmark triangulation filters \
    py_newton_optimizer field_sampler parametrization \
    mesh_utilities inflatables_parametrization inflation wall_generation

# The existing campaign template uses this path for the cutter.
cmake -S mesh_plane_cut -B mesh_plane_cut/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DMESH_PLANE_CUT_BUILD_TESTS=OFF
cmake --build mesh_plane_cut/build --parallel "${BUILD_JOBS:-2}" --target mesh_plane_cut
