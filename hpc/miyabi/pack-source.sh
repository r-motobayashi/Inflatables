#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 && ( $# != 3 || ${2:-} != --bo-settings ) ]]; then
    printf 'Usage: bash hpc/miyabi/pack-source.sh OUTPUT.tar.gz [--bo-settings BO_SETTINGS.json]\n' >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
output=$1
extra=()
if [[ $# == 3 ]]; then
    listing=$(mktemp)
    trap 'rm -f -- "$listing"' EXIT
    PYTHONDONTWRITEBYTECODE=1 python3 -B -s "$root/hpc/miyabi/pack_bo_settings.py" "$3" >| "$listing"
    while IFS= read -r -d '' path; do
        extra+=("$path")
    done < "$listing"
    extra+=(python/Demos/PlaneCutBayesianOptimization.ipynb
            python/Demos/PlaneCutBayesianOptimizationReadOnly.ipynb
            python/Demos/PlaneCutBOGridSearchReadOnly.ipynb)
fi
set -o noclobber

tar_command=(tar)
if [[ $(uname -s) == Darwin ]]; then
    # Keep Mac extended attributes and flags out of archives extracted by GNU tar.
    tar_command=(/usr/bin/tar --no-xattrs --no-acls --no-fflags --no-mac-metadata)
fi

# Read the working tree, including the edits and dependencies in the submodules.
# Only explicitly selected experiments and notebooks are included with the sources.
(
    cd "$root"
    COPYFILE_DISABLE=1 "${tar_command[@]}" -czf - \
        --exclude='.git' --exclude='.DS_Store' --exclude='.cache' \
        --exclude='__pycache__' --exclude='.ipynb_checkpoints' \
        --exclude='*.so' --exclude='*.dylib' --exclude='*.o' --exclude='*.a' \
        --exclude='mesh_plane_cut/build' --exclude='mesh_plane_cut/example_output' \
        CMakeLists.txt LICENSE README.md cmake 3rdparty python_bindings wall_generation \
        mesh_plane_cut tests hpc/miyabi ./*.hh ./*.cc python/*.py \
        examples/asymmetric_gourd.msh examples/paraboloid.hh \
        experiments/plane_cut_grid_settings.example.json \
        experiments/plane_cut_grid_u_settings.example.json \
        experiments/plane_cut_bayesian_optimization_settings.example.json \
        experiments/plane_cut_bayesian_optimization_mh_settings.example.json \
        python/Demos/PlaneCutBayesianOptimizationMH.ipynb \
        python/Demos/PlaneCutBayesianOptimizationMHReadOnly.ipynb \
        python/Demos/inverse_design_batch_config.example.json \
        python/Demos/cut_configuration_config.example.json ${extra[@]+"${extra[@]}"}
) > "$output"
printf 'Wrote %s\n' "$output"
