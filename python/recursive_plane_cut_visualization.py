"""Read-only recursive result views and explicit SVG collection."""

import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4
from zipfile import ZipFile

import plane_cut_bayesian_optimization as bo
from plane_cut_bayesian_optimization_archive import _read_manifest as _read_bo_manifest, _rebase
from plane_cut_bayesian_optimization_state import StateError, ensure_inside, read_json, sha256, sync_dir
from recursive_plane_cut_optimization import _part_error, _read_manifest, summary


def browse(run_dir):
    run = Path(run_dir).expanduser().absolute()
    ensure_inside(run.parent, run)
    manifest = _read_manifest(run)
    recorded = Path(manifest["recorded_run_dir"])
    state = read_json(run / "checkpoint.json")
    if (run / "RUN_COMMITTED").is_file() and manifest["run_id"] != recorded.name:
        raise StateError("Saved recursive run identity is inconsistent")
    return {"run": run, "recorded": recorded, "manifest": manifest,
            "state": _rebase(state, recorded, run, None, None) if run != recorded else state,
            "summary": summary(state, manifest)}


def node_search(saved, node_id, *, baseline=False):
    job = saved["state"]["jobs"]["baseline" if baseline else node_id]
    run = ensure_inside(saved["run"], saved["run"] / job["bo_run"])
    if not (run / "RUN_COMMITTED").is_file():
        return None
    manifest, _ = _read_bo_manifest(run)
    search = bo._result_snapshot(run, manifest, strict_artifacts=False)
    inspection = search["manifest"]["inspection"]["input_manifest"]
    design = saved["state"]["nodes"][node_id]["design"]
    inspection["original_mesh"] = design["path"]
    if saved["run"] != saved["recorded"]:
        for key in ("trials", "grid", "mh"):
            if key not in search:
                continue
            search[key] = _rebase(search[key], saved["recorded"], saved["run"], None, None)
    return search


def mh_summary(search):
    """Return only saved MH diagnostics, including plans with no eligible GP."""
    plan = search.get("mh")
    if not plan:
        return None
    return {"状態": plan["status"], "出発点": plan["start_trial_numbers"],
            "提案数": plan["proposed_transitions"], "MH採択数": plan["accepted_transitions"],
            "計画候補数": plan["planned"], "確定候補数": plan["completed"],
            "BO最良試行": plan["bo_best_trial_number"], "MH最良試行": plan["mh_best_trial_number"],
            "探索時の最良試行": plan["best_trial_number"]}


def candidate_rows(saved, node_id):
    from plane_cut_bayesian_optimization_display import trial_rows

    search = node_search(saved, node_id)
    if not search:
        return []
    node = saved["state"]["nodes"][node_id]
    ranking = {r["trial"]: r for d in node.get("decisions", []) for r in d["ranking"]}
    rows = trial_rows(search)
    for row, trial in zip(rows, search["trials"], strict=True):
        result = trial["result"] or {}
        row.update(ranking.get(row["trial_number"], {}))
        row["snapshot_rms"] = result.get("normalized_rms")
        row["local_rms"] = (result.get("row") or {}).get("local_normalized_rms")
        row["reference_diagnostic"] = result.get("reason")
    return rows


def leaf_rows(saved):
    manifest = saved["manifest"]
    return [{"ID": n["id"], "深さ": n["depth"], "RMS": _part_error(n, manifest), "面積": n["moments"][0],
             "境界数": n["topology"].get("boundary_loop_count"), "Euler標数": n["topology"].get("euler_characteristic"),
             "閾値達成": _part_error(n, manifest) <= manifest["config"]["rms_threshold"],
             "Observed": n["observed"], "Verified": n["verified"], "状態": n["status"],
             "SVG": bool(n["fabrication"] and n["fabrication"]["complete"])}
            for n in (saved["state"]["nodes"][i] for i in saved["state"]["leaves"])]


def global_figures(saved):
    from plotly import graph_objects as go

    state = saved["state"]
    nodes = state["nodes"]
    levels = {}
    positions = {}
    for node in sorted(nodes.values(), key=lambda n: (n["depth"], n["id"])):
        level = node["depth"]
        positions[node["id"]] = (levels.get(level, 0), -level)
        levels[level] = levels.get(level, 0) + 1
    for node_id, (x, y) in positions.items():
        positions[node_id] = (x - (levels[-y] - 1) / 2, y)
    edges_x, edges_y = [], []
    for node in nodes.values():
        if node["parent"] is not None:
            x, y = positions[node["id"]]
            px, py = positions[node["parent"]]
            edges_x.extend((px, x, None))
            edges_y.extend((py, y, None))
    tree = go.Figure([
        go.Scatter(x=edges_x, y=edges_y, mode="lines", line={"color": "#8795a1"}, hoverinfo="skip"),
        go.Scatter(x=[positions[i][0] for i in nodes], y=[positions[i][1] for i in nodes],
                   text=list(nodes), mode="markers+text", textposition="top center",
                   customdata=[[n.get("rms"), n["status"]] for n in nodes.values()],
                   hovertemplate="%{text}<br>RMS %{customdata[0]}<br>%{customdata[1]}<extra></extra>"),
    ])
    tree.update_layout(title="分割ツリー", showlegend=False, xaxis={"visible": False},
                       yaxis={"title": "深さ", "tickvals": list(range(-max(levels), 1)),
                              "ticktext": list(range(max(levels), -1, -1))})
    accepted = [h for h in state["history"] if h["chosen_trial"] is not None and h["after"] is not None]
    history = go.Figure(go.Scatter(x=list(range(1, len(accepted) + 1)), y=[h["after"] for h in accepted],
                                   mode="lines+markers", text=[f"{h['node_id']} · N={h['N']}" for h in accepted]))
    history.update_layout(title="全体の正規化RMS", xaxis_title="採用・初期化の順番", yaxis_title="全体RMS")
    counts = go.Figure(go.Scatter(x=[h["N"] for h in accepted], y=[h["after"] for h in accepted],
                                  mode="lines+markers"))
    counts.update_layout(title="RMSとパーツ数", xaxis_title="パーツ数", yaxis_title="全体RMS")
    return tree, history, counts


def _payload(run, path, digest):
    path = ensure_inside(run, Path(path))
    if not path.is_file() or not digest or sha256(path) != digest:
        raise StateError(f"Saved artifact missing or hash mismatch: {path}")
    return path


def shape_figure(saved, *, node_id=None, trial_number=None, leaf_ids=None, original=True, opacity=.75,
                 color_by_error=False, surface_mode="mid_surface"):
    import numpy as np
    from plotly import graph_objects as go
    from plotly.colors import sample_colorscale
    from cut_configuration_comparison import _plane_geometry
    from inverse_design_batch_inputs import read_msh22
    from inverse_design_batch_visualization_data import _load_surface, surface_arrays

    run, manifest = saved["run"], saved["manifest"]
    context = manifest["root"]["input_manifest"]
    transform = context["common_transform"]
    figure = go.Figure()
    colors = ["#296ca4", "#df8a39", "#498863", "#904f9d", "#b7555d", "#348480"]
    state = saved["state"]

    def add(vertices, faces, name, alpha, color, hidden=False):
        figure.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                 i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                                 name=name, opacity=alpha, color=color, showlegend=True,
                                 visible="legendonly" if hidden else True))

    plane = None
    if trial_number is not None:
        search = node_search(saved, node_id)
        trial = next((t for t in search["trials"] if t["proposal"]["trial_number"] == trial_number), None) if search else None
        if not trial or not trial["result"] or not trial["result"].get("row"):
            raise ValueError("選択した試行に保存済み形状がありません")
        row = trial["result"]["row"]
        plane = row["plane"]
        errors = {p["part_id"]: p.get("moments") for p in row["parts"]}
        parts = [(p["part_id"], p, _part_error({"moments": errors.get(p["part_id"])}, manifest))
                 for p in row["part_references"]]
    else:
        selected = state["leaves"] if leaf_ids is None else leaf_ids
        if any(i not in state["leaves"] for i in selected):
            raise ValueError("最終leafを選択してください")
        parts = [(i, state["nodes"][i]["artifacts"], state["nodes"][i]["rms"]) for i in selected]
    errors = [error for _, _, error in parts if error is not None]
    maximum = max(errors, default=0)
    # Spread distinct leaf errors across the palette even when RMS values cluster.
    levels = sorted(set(errors))
    ranks = {value: rank for rank, value in enumerate(levels)}
    final_scale = ["#1746ba", "#00a6d6", "#17a65a", "#ffbf00", "#dc2525"]
    for index, (name, ref, error) in enumerate(parts):
        color = colors[index % len(colors)]
        if color_by_error and error is not None:
            if trial_number is None and len(levels) > 1:
                color = sample_colorscale(final_scale, ranks[error] / (len(levels) - 1))[0]
            elif trial_number is not None and maximum:
                color = sample_colorscale("Viridis", error / maximum)[0]
        path = _payload(run, ref["shape_path"], ref["shape_sha256"])
        vertices, faces, _ = _load_surface(path, name)
        part = {"part_id": name, "valid": True, "vertices": vertices, "faces": faces,
                "paths": {"final_surface": path}, "hashes": {"final_surface": ref["shape_sha256"]}}
        for surface, v, f in surface_arrays(part, surface_mode):
            add(v, f, f"{name} · {surface}", opacity, color)
        target = _payload(run, ref["reference_target_path"], ref["reference_target_sha256"])
        v, f, _ = _load_surface(target, f"{name} target")
        add(v, f, f"{name} · 目標面", .25, color, hidden=trial_number is None)
    if original:
        mesh = read_msh22(_payload(run, run / "original_target.msh", context["mesh_sha256"]))
        v = mesh.vertices * transform["scale"] + transform["translation"]
        add(v, mesh.faces, "元目標", .16, "#778392")
    if plane:
        bounds = [np.asarray(context[f"bbox_{edge}"]) * transform["scale"] + transform["translation"]
                  for edge in ("min", "max")]
        vertices, faces = _plane_geometry({"plane": plane, "common_transform": transform}, bounds)
        add(vertices, faces, "カット平面", .2, "#917f73")
    figure.update_layout(scene={"aspectmode": "data"}, margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=650,
                         legend={"x": 0, "y": 1, "xanchor": "left", "yanchor": "top"})
    return figure


def export_svg(saved, *, leaf_ids=None):
    """Copy the saved SVG bytes for an explicitly selected leaf set."""
    from plane_cut_grid_search_export import REQUIRED_SVGS, _svg_bytes

    run, state = saved["run"], saved["state"]
    leaf_ids = list(state["leaves"] if leaf_ids is None else leaf_ids)
    if not leaf_ids or len(set(leaf_ids)) != len(leaf_ids) or any(i not in state["leaves"] for i in leaf_ids):
        raise ValueError("Select unique final leaf IDs")
    entries, contents = [], {}
    settings = None
    for i in leaf_ids:
        node = state["nodes"][i]
        fabrication = node["fabrication"]
        if not fabrication or not fabrication["complete"]:
            raise StateError(f"{i}: fabrication is incomplete: {fabrication and fabrication['reasons']}")
        if settings is not None and settings != fabrication["settings"]:
            raise StateError(f"{i}: fabrication settings differ within the selection")
        settings = fabrication["settings"]
        part = fabrication["part"]
        for name, digest in part["source_hashes"].items():
            source = part["source_run"] if name == "config.json" else part["source_part_dir"]
            _payload(run, Path(source) / name, digest)
        files, names = [], set()
        for file in part["files"]:
            path = _payload(run, file["source_file"], file["sha256"])
            relative = path.relative_to(Path(part["source_part_dir"]) / "fabrication")
            name = (Path(i) / relative).as_posix()
            data = _svg_bytes(path)
            if name in contents or hashlib.sha256(data).hexdigest() != file["sha256"]:
                raise StateError(f"{i}: SVG bytes differ from the saved inventory")
            names.add(relative.as_posix())
            contents[name] = data
            files.append({"file": name, "sha256": file["sha256"], "source": path.relative_to(run).as_posix()})
        if not set(REQUIRED_SVGS) <= names:
            raise StateError(f"{i}: required SVGs are missing")
        entries.append({"id": i, "plane_path": node["plane_path"], "rms": node["rms"], "observed": node["observed"],
                        "verified": node["verified"], "source_candidate": part["candidate_id"], "files": files})
    export = ensure_inside(run, run / "exports")
    export.mkdir(exist_ok=True)
    path = export / f"fabrication_{uuid4().hex}.zip"
    receipt = {"schema_version": 1, "run_id": saved["manifest"]["run_id"], "generation": state["generation"],
               "full_leaf_set": set(leaf_ids) == set(state["leaves"]), "settings": settings, "parts": entries}
    with tempfile.NamedTemporaryFile(dir=export, suffix=".zip") as staging:
        with ZipFile(staging.name, "w") as archive:
            archive.writestr("manifest.json", json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)
        with ZipFile(staging.name) as archive:
            if archive.testzip() is not None:
                raise StateError("SVG archive failed validation")
        import os
        os.fsync(staging.fileno())
        os.link(staging.name, path)
        sync_dir(export)
    return path
