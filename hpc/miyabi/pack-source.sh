#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: bash hpc/miyabi/pack-source.sh OUTPUT.tar.gz\n' >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
output=$1
set -o noclobber

# Read the working tree, including the edits and dependencies in the submodules.
# The explicit file list keeps local environments, experiments and notebooks out.
(
    cd "$root"
    COPYFILE_DISABLE=1 tar -czf - \
        --exclude='.git' --exclude='.DS_Store' --exclude='.cache' \
        --exclude='__pycache__' --exclude='.ipynb_checkpoints' \
        --exclude='*.so' --exclude='*.dylib' --exclude='*.o' --exclude='*.a' \
        --exclude='mesh_plane_cut/build' --exclude='mesh_plane_cut/example_output' \
        CMakeLists.txt LICENSE README.md cmake 3rdparty python_bindings wall_generation \
        mesh_plane_cut tests hpc/miyabi ./*.hh ./*.cc python/*.py \
        examples/asymmetric_gourd.msh experiments/plane_cut_grid_settings.example.json \
        python/Demos/inverse_design_batch_config.example.json \
        python/Demos/cut_configuration_config.example.json
) > "$output"
printf 'Wrote %s\n' "$output"
