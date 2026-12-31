"""Print NUL-delimited repository paths needed by an explicitly selected BO JSON."""

import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
ALREADY_PACKED = {
    "examples/asymmetric_gourd.msh", "examples/paraboloid.hh",
    "experiments/plane_cut_grid_settings.example.json",
    "experiments/plane_cut_bayesian_optimization_settings.example.json",
    "experiments/plane_cut_bayesian_optimization_mh_settings.example.json",
    "python/Demos/inverse_design_batch_config.example.json",
    "python/Demos/cut_configuration_config.example.json",
}


def _file(path, name):
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(ROOT):
        raise ValueError(f"{name} is outside the checkout: {path}. Copy it into the checkout and use a relative JSON path.")
    for directory in (path, *path.parents):
        if directory == ROOT:
            break
        if directory.is_symlink():
            raise ValueError(f"{name} uses a symbolic link: {directory}. Copy the file into the checkout before packing.")
    if not path.is_file():
        raise ValueError(f"Missing {name}: {path}")
    return path


def _reference(source, key):
    value = json.loads(source.read_bytes()).get(key)
    if not isinstance(value, str) or not value or Path(value).is_absolute() or value.startswith("~"):
        raise ValueError(f"{source}: use a repository-relative {key} path from the containing JSON directory")
    return _file(source.parent / value, key)


def packing_paths(settings):
    settings = _file(settings, "BO settings")
    mesh = _reference(settings, "original_mesh")
    campaign = _reference(settings, "campaign_template")
    batch = _reference(campaign, "batch_template")
    names = dict.fromkeys(p.relative_to(ROOT).as_posix() for p in (settings, mesh, campaign, batch))
    return [f"./{name}" for name in names if name not in ALREADY_PACKED]


if __name__ == "__main__":
    try:
        for name in packing_paths(Path(sys.argv[1])):
            sys.stdout.buffer.write(os.fsencode(name) + b"\0")
    except (OSError, ValueError, AttributeError) as error:
        raise SystemExit(f"Cannot pack BO inputs: {error}") from error
