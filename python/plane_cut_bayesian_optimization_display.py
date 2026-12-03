"""Saved-only notebook views and explicit fabrication export for plane-cut BO."""
from __future__ import annotations

from contextlib import redirect_stdout
from html import escape
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

_AXIS = {"phi_deg": "方位角 φ（度）", "psi_deg": "仰角 ψ（度）", "u": "投影内の相対位置 u"}
_COMPARISON_KEYS = (
    "original_mesh_sha256", "common_transform", "domain", "cutter", "constraints",
    "batch", "evaluation", "quality_policy", "execution", "environment", "reuse",
)


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _observed(result):
    row = result.get("row") or {}
    rms = result.get("normalized_rms")
    if row.get("observed_eligible") is True and _finite_number(rms) and rms >= 0:
        return rms
    return None


def trial_rows(saved):
    """Use the adopted objective and preserve pending, rejected and failed rows."""
    rows = []
    uses_imputation = (saved.get("manifest") or {}).get("training_policy") == "worst_observed_rms"
    if uses_imputation:
        from plane_cut_bayesian_optimization import training_observations

        gp_targets = {item["trial_number"]: item for item in training_observations(saved["trials"])}
    checkpoint = saved.get("checkpoint") or {}
    for trial in saved["trials"]:
        proposal, result = trial["proposal"], trial["result"]
        plane = proposal.get("plane") or {}
        angles = plane.get("canonical") or {}
        result = result or {}
        scored = result.get("row") or {}
        references = result.get("references") or {}
        timings = result.get("timings") or {}
        reasons = result.get("reason") or plane.get("geometry_reason") or []
        if not isinstance(reasons, list):
            reasons = [reasons]
        objective = _observed(result)
        gp_target = gp_targets.get(proposal["trial_number"]) if uses_imputation else None
        training = {
            "gp_training_rms": gp_target["normalized_rms"] if gp_target is not None else None,
            "gp_training_imputed": gp_target["imputed"] if gp_target is not None else None,
        } if uses_imputation else {}
        committed = trial["result"] is not None
        pending_status = ("pending" if checkpoint.get("status") not in ("interrupted", "blocked")
                          else checkpoint["status"])
        rows.append({
            "trial_number": proposal["trial_number"],
            "phi_deg": angles.get("phi_deg"),
            "psi_deg": angles.get("psi_deg"),
            "u": angles.get("u"),
            "d_input": plane.get("effective_d") if plane.get("effective_d") is not None else plane.get("d"),
            "normalized_rms": objective,
            **training,
            "observed": objective is not None,
            "verified": objective is not None and scored.get("verified_eligible") is True,
            "state": (result.get("status") or result.get("state") or "finished") if committed else pending_status,
            "committed": committed,
            "resumed": result.get("resumed"),
            "geometry": result.get("geometry_status") or plane.get("geometry_status"),
            "evaluation": result.get("evaluation_status"),
            "reasons": [
                item for item in [*reasons, result.get("score_reason"),
                                  checkpoint.get("reason") if not committed else None] if item
            ],
            "artifact_diagnostics": trial.get("artifact_diagnostics", []),
            "fabrication_complete": scored.get("fabrication_complete"),
            "candidate_id": scored.get("candidate_id") or plane.get("candidate_id"),
            "campaign": references.get("campaign_dir"),
            "report": references.get("report_dir"),
            "source_run": scored.get("source_run"),
            "proposal_source": proposal.get("proposal_source"),
            "timings": timings,
            "counts": result.get("counts") or {},
            "original_compute_seconds": timings.get("original_compute_seconds", scored.get("original_compute_seconds")),
            "lookup_validation_seconds": timings.get("cache_validation_seconds", scored.get("lookup_validation_seconds")),
            "wall_seconds": timings.get("wall_seconds", scored.get("wall_seconds")),
        })
    return rows


def best_so_far(rows, *, through_step=None):
    """Track minima at every committed trial, including positions of failures."""
    best, series = None, []
    for row in rows:
        index = row["trial_number"]
        if not row.get("committed", row["state"] != "pending") or (through_step is not None and index > through_step):
            continue
        rms = row["normalized_rms"]
        if rms is not None:
            best = rms if best is None else min(best, rms)
        series.append({"trial_number": index, "best_rms": best, "failed": rms is None})
    return series


def _resolved_comparison_conditions(saved):
    manifest = saved["manifest"]
    inspection = manifest.get("inspection") or {}
    frozen = inspection.get("comparison_conditions") or {}
    signature = frozen.get("group_signature") or {}
    input_manifest = inspection.get("input_manifest") or {}
    settings = manifest.get("settings") or {}
    campaign = inspection.get("resolved_campaign_config") or {}
    bounds = settings.get("u_bounds")
    return {
        "original_mesh_sha256": input_manifest.get("mesh_sha256"),
        "common_transform": input_manifest.get("common_transform"),
        "domain": {"phi_deg": [0, 360], "psi_deg": [0, 90], "u": bounds,
                   "symmetry": "upper_hemisphere"} if bounds is not None else None,
        "cutter": frozen.get("cutter"),
        "constraints": {"geometry": campaign.get("constraints"), "K": settings.get("target_part_count")}
        if campaign.get("constraints") is not None else None,
        "batch": signature.get("numerical_profile"),
        "evaluation": frozen.get("evaluation_spec"),
        "quality_policy": {"scoring": signature["quality_policy"], "ranking": campaign.get("comparison"),
                           "solver": campaign.get("quality_policy")} if "quality_policy" in signature else None,
        "execution": {**(signature.get("numerical_profile") or {}).get("execution_profile", {}),
                      "threads": settings.get("threads")} if signature.get("numerical_profile") else None,
        "environment": frozen.get("environment_fingerprint"),
        "reuse": campaign.get("reuse"),
    }


def comparison_ledger(saved):
    """Return machine-readable trial costs without filling unknown times or launches."""
    config = saved["manifest"].get("settings") or {}
    return {
        "schema_version": 1,
        "method": "BO",
        "run": str(saved["run_dir"]),
        "conditions": _resolved_comparison_conditions(saved),
        "declaration": {"seed": config.get("seed"), "budget": config.get("max_attempts"),
                        "initial_sobol_attempts": config.get("initial_sobol_attempts"),
                        "training_policy": saved["manifest"].get("training_policy"),
                        "algorithm": "scrambled Sobol, SingleTaskGP, LogEI"},
        "checkpoint": saved.get("checkpoint"),
        "trials": trial_rows(saved),
    }


def load_comparison_ledger(path):
    """Read a caller-declared Grid or Random ledger without starting a new run."""
    path = Path(path).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError("比較台帳の既存JSONを絶対パスで指定してください。")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or value.get("method") not in ("Grid", "Random")
            or not isinstance(value.get("conditions"), dict)
            or not isinstance(value.get("declaration"), dict)):
        raise ValueError("比較台帳には schema_version=1、method、conditions、declaration が必要です。")
    if value.get("trials") is not None:
        if not isinstance(value["trials"], list):
            raise ValueError("trials は順序付きの配列または null を指定してください。")
        for index, row in enumerate(value["trials"], 1):
            if (not isinstance(row, dict) or row.get("trial_number") != index
                    or not isinstance(row.get("observed"), bool)
                    or not isinstance(row.get("state"), str)
                    or "normalized_rms" not in row):
                raise ValueError("試行番号は1から順に並べ、試行の状態・Observed・採点を記録してください。")
            if row["observed"] and (not _finite_number(row["normalized_rms"]) or row["normalized_rms"] < 0):
                raise ValueError("Observed は有限かつ非負の正規化RMSがある試行に指定してください。")
            if not row["observed"]:
                row["normalized_rms"] = None
    return value


def compare_ledgers(reference, other, *, budget):
    """Report condition differences and compare only a common declared trial prefix."""
    if type(budget) is not int or budget < 1:
        raise ValueError("比較試行数は正の整数で指定してください。")
    left, right = reference["conditions"], other["conditions"]
    differences = [
        {"条件": key, reference["method"]: left.get(key), other["method"]: right.get(key)}
        for key in dict.fromkeys((*_COMPARISON_KEYS, *left, *right))
        if left.get(key) is None or right.get(key) is None or left.get(key) != right.get(key)
    ]
    for ledger in (reference, other):
        declared = ledger["declaration"].get("budget")
        if type(declared) is not int or declared < budget:
            differences.append({"条件": f"{ledger['method']} の試行予算", "宣言": declared, "要求": budget})
    if other["method"] == "Random":
        left_seed, right_seed = (entry["declaration"].get("seed") for entry in (reference, other))
        if left_seed is None or left_seed != right_seed:
            differences.append({"条件": "探索seed", reference["method"]: left_seed, other["method"]: right_seed})
    history = {}
    summaries = []
    for ledger in (reference, other):
        rows = ledger["trials"]
        if rows is None:
            continue
        prefix = [row for row in rows if row["trial_number"] <= budget]
        history[ledger["method"]] = best_so_far(prefix)
        values = [row["normalized_rms"] for row in prefix if row["normalized_rms"] is not None]
        finalized = len(history[ledger["method"]])
        completed = [row for row in prefix if row.get("committed", row["state"] != "pending")]
        counts = {field: [(row.get("counts") or {}).get(field) for row in completed] for field in (
            "cutter_launches", "heavy_launches", "part_launches", "reuse_count", "launch_unknown",
        )}
        totals = {field: sum(value for value in items if _finite_number(value)) if all(
            _finite_number(value) for value in items
        ) else None for field, items in counts.items()}
        totals["cutter_candidate_count"] = sum(value > 0 for value in counts["cutter_launches"]) if (
            totals["cutter_launches"] is not None
        ) else None
        totals["heavy_candidate_count"] = sum(value > 0 for value in counts["heavy_launches"]) if (
            totals["heavy_launches"] is not None
        ) else None
        summaries.append({
            "手法": ledger["method"],
            "確定試行": finalized,
            "Observed": len(values),
            "Observed非適格率": (finalized - len(values)) / finalized if finalized else None,
            "最良RMS": min(values) if values else None,
            "成立した起動・再利用": totals,
            "今回の実行時間": [row.get("wall_seconds") for row in prefix],
            "時間内訳": [row.get("timings") for row in prefix],
            "既知の元計算時間": [row.get("original_compute_seconds") for row in prefix],
            "今回の照合時間": [row.get("lookup_validation_seconds") for row in prefix],
        })
    complete = len(history) == 2 and all(len(rows) == budget for rows in history.values())
    return {"comparable": not differences and complete, "differences": differences,
            "complete_history": complete, "history": history, "summaries": summaries}


def inspect_grid_reference(experiment_dir, report_path):
    """Inspect an explicitly supplied committed legacy report without inferring trial order."""
    from plane_cut_grid_search import load_grid_report

    experiment, report_path = (Path(value).expanduser() for value in (experiment_dir, report_path))
    if not experiment.is_absolute() or not report_path.is_absolute():
        raise ValueError("旧グリッドの実験と確定レポートを、どちらも絶対パスで指定してください。")
    report = load_grid_report(experiment, report_path)
    manifest = report["input_manifest"]
    conditions = {
        "original_mesh_sha256": manifest.get("mesh_sha256"),
        "common_transform": manifest.get("common_transform"),
        "evaluation": report.get("evaluation_spec"),
    }
    entries = []
    for row in report["rows"]:
        entries.append({key: row.get(key) for key in (
            "candidate_id", "display_grid", "plane", "comparison_group", "group_signature",
            "normalized_rms", "observed_eligible", "verified_eligible", "original_compute_seconds",
            "lookup_validation_seconds", "wall_seconds", "reused_part_count",
        )})
    return {"schema_version": 1, "method": "Grid", "run": str(report_path),
            "conditions": conditions, "trials": None, "declaration": {},
            "reference_rows": entries}


def _history_figure(history):
    import plotly.graph_objects as go

    figure = go.Figure()
    colors = ("#157f86", "#ba491f", "#6451a5")
    max_step = 0
    for index, (label, series) in enumerate(history.items()):
        color = colors[index % len(colors)]
        steps = [row["trial_number"] for row in series]
        if steps:
            max_step = max(max_step, max(steps))
        figure.add_scatter(x=steps, y=[row["best_rms"] for row in series], mode="lines+markers",
                           line={"shape": "hv", "color": color}, name=label, connectgaps=False)
        failed = [row for row in series if row["failed"]]
        figure.add_scatter(
            x=[row["trial_number"] for row in failed], y=[-index] * len(failed), yaxis="y2",
            mode="markers", marker={"color": color, "symbol": "x", "size": 8},
            name=f"{label} Observed非適格", hovertemplate="試行 %{x}<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title="Observedの最良値の推移", template="plotly_white",
        xaxis={"title": "確定試行番号", "dtick": 1, "range": [0.5, max(1, max_step) + 0.5]},
        yaxis={"title": "正規化RMS", "domain": [0.17, 1]},
        yaxis2={"title": "非適格", "domain": [0, 0.13], "showticklabels": False,
                "range": [-max(1, len(history)), 1]},
        legend={"orientation": "h"},
    )
    return figure


def _scatter_figure(rows, through_step):
    import plotly.graph_objects as go

    eligible = [row["normalized_rms"] for row in rows if row["observed"]]
    low, high = (min(eligible), max(eligible)) if eligible else (0, 1)
    if low == high:
        high += max(abs(high) * 0.01, 1e-12)
    visible = [row for row in rows if row["trial_number"] <= through_step and row["committed"]]
    plottable = [row for row in visible if all(_finite_number(row.get(key)) for key in _AXIS)]
    figure = go.Figure()
    for label, symbol, predicate in [
        ("Verified", "diamond", lambda row: row["verified"]),
        ("Observed（暫定）", "circle", lambda row: row["observed"] and not row["verified"]),
        ("Observed非適格", "x", lambda row: not row["observed"]),
    ]:
        group = [row for row in plottable if predicate(row)]
        if not group:
            continue
        marker = {"symbol": symbol, "size": 6}
        if group[0]["observed"]:
            marker.update(color=[row["normalized_rms"] for row in group], coloraxis="coloraxis")
        else:
            marker.update(color="#778899")
        figure.add_scatter3d(
            x=[row["phi_deg"] for row in group], y=[row["psi_deg"] for row in group],
            z=[row["u"] for row in group], mode="markers", marker=marker, name=label,
            text=[f"試行 {row['trial_number']} · RMS {row['normalized_rms']}"
                  + (f" · {escape(str(row['geometry']))}" if row["geometry"] else "") for row in group],
            hovertemplate="%{text}<br>φ %{x}° · ψ %{y}° · u %{z}<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title=f"切断面のパラメータ空間 · 試行 {through_step} まで", template="plotly_white",
        coloraxis={"colorscale": "Viridis", "cmin": low, "cmax": high, "colorbar": {"title": "正規化RMS"}},
        scene={f"{axis}axis": {"title": label} for axis, label in zip("xyz", _AXIS.values())},
        legend={"orientation": "h"},
    )
    if len(plottable) < len(visible):
        figure.add_annotation(text=f"座標を取得できなかった {len(visible) - len(plottable)} 件は試行表に表示。",
                              x=0, y=0, xref="paper", yref="paper", showarrow=False)
    return figure


def prediction_choices(saved, *, through_step):
    """List saved fits that were produced no later than the selected trial."""
    return [
        (trial["proposal"]["trial_number"], trial["proposal"]["predictions"])
        for trial in saved["trials"]
        if trial["proposal"].get("predictions")
        and trial["proposal"]["predictions"]["fit_through_trial"] <= through_step
    ]


def _prediction_figure(saved, through_step, fit_trial, axes, fixed_normalized):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    choices = dict(prediction_choices(saved, through_step=through_step))
    if not choices:
        latest = next((trial["proposal"] for trial in reversed(saved["trials"])
                       if trial["proposal"]["trial_number"] <= through_step), {})
        model = latest.get("model") or {}
        reason = model.get("fit_reason") or latest.get("proposal_source")
        note = f"（直近の記録 {escape(str(reason))}）" if reason else ""
        return None, f"表示範囲に保存されたGP予測がありません。学習点不足やfitの状態は試行記録から確認できます。{note}"
    fit_trial = max(choices) if fit_trial is None else fit_trial
    if fit_trial not in choices:
        return None, "選択した番号に保存済みGP予測はありません。"
    prediction = choices[fit_trial]
    selected = next((section for section in prediction["sections"]
                     if (section["x_name"], section["y_name"]) == tuple(axes)
                     and section["fixed_normalized"] == fixed_normalized), None)
    if selected is None:
        return None, "選択した断面の予測配列は保存されていません。"
    x_axis, y_axis, fixed = (selected[key] for key in ("x_name", "y_name", "fixed_name"))
    fixed_value = selected["fixed_value"]
    x_values, y_values = selected["x_values"], selected["y_values"]
    fit_through = prediction["fit_through_trial"]
    trials = {trial["proposal"]["trial_number"]: trial for trial in saved["trials"]}
    model = trials[fit_trial]["proposal"].get("model") or {}
    trained = model.get("training_observations", [])
    settings = (saved.get("manifest") or {}).get("settings") or {}
    bounds = settings.get("u_bounds")
    groups = {}
    for item in trained:
        trial = trials[item["trial_number"]]
        unit = item.get("unit")
        if bounds is not None and unit is not None:
            low, high = bounds
            coords = {"phi_deg": 360 * unit[0], "psi_deg": 90 * unit[1], "u": low + (high - low) * unit[2]}
        else:
            coords = (trial["proposal"].get("plane") or {}).get("canonical") or {}
        if not all(_finite_number(coords.get(name)) for name in (x_axis, y_axis, fixed)):
            continue
        imputed = item.get("imputed") is True
        rms = item.get("normalized_rms")
        if rms is None and not imputed:
            rms = _observed(trial.get("result") or {})
        if not _finite_number(rms):
            continue
        on_slice = math.isclose(coords[fixed], fixed_value, rel_tol=0, abs_tol=1e-10)
        groups.setdefault((imputed, on_slice), []).append((item["trial_number"], coords, rms))
    figure = make_subplots(rows=1, cols=2, horizontal_spacing=.17,
                           subplot_titles=("RMSの予測平均", "潜在関数の標準偏差"))
    for col, key in enumerate(("mean_rms", "std_rms"), 1):
        figure.add_trace(go.Heatmap(
            x=x_values, y=y_values, z=selected[key], colorscale="Viridis" if col == 1 else "Cividis",
            colorbar={"x": .43 if col == 1 else 1.02, "len": .72},
            hovertemplate="%{x} · %{y} · %{z:.5g}<extra></extra>",
        ), row=1, col=col)
        for (imputed, on_slice), points in sorted(groups.items()):
            kind = "補完RMS" if imputed else "観測RMS"
            location = "断面上" if on_slice else "断面外（投影）"
            symbol = "x" if imputed else "diamond"
            figure.add_trace(go.Scatter(
                x=[coords[x_axis] for _, coords, _ in points], y=[coords[y_axis] for _, coords, _ in points], mode="markers",
                marker={"symbol": symbol if on_slice else symbol + "-open", "size": 9,
                        "color": "#ff9e38" if imputed else "white",
                        "line": {"color": "#182237", "width": 1.3}},
                name=f"{kind} · {location}", showlegend=col == 1,
                text=[f"試行 {number} · {kind} {rms:.5g} · {_AXIS[fixed]} {coords[fixed]:.5g}"
                      for number, coords, rms in points],
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            ), row=1, col=col)
        figure.update_xaxes(title_text=_AXIS[x_axis], row=1, col=col)
        figure.update_yaxes(title_text=_AXIS[y_axis], row=1, col=col)
    figure.update_layout(title=f"{_AXIS[fixed]} = {fixed_value:.5g} · 試行 {fit_through} までの学習",
                         template="plotly_white", legend={"orientation": "h"})
    imputed_count = prediction.get("imputed_count", sum(item.get("imputed") is True for item in trained))
    observed_count = prediction.get("observed_count", prediction["observation_count"] - imputed_count)
    note = f"学習観測 {observed_count} 件"
    if "imputed_count" in prediction or imputed_count:
        note += f"、補完した学習点 {imputed_count} 件"
    note += f"。 モデル参照 {escape(str(prediction['model_ref']))}。"
    return figure, note


def _page(*sections, title):
    return (f'<!doctype html><html lang="ja"><meta charset="utf-8"><title>{escape(title)}</title>'
            '<body style="margin:0;font:14px sans-serif;color:#202530">'
            + "".join(sections) + "</body></html>")


def iframe_html(page, *, title, height):
    return (f'<iframe title="{escape(title, quote=True)}" sandbox="allow-scripts" loading="lazy" '
            f'style="width:100%;height:{int(height)}px;border:0" srcdoc="{escape(page, quote=True)}"></iframe>')


def _plotly_html(figure, *, first, height):
    return figure.to_html(full_html=False, include_plotlyjs=first, default_height=height,
                          config={"displaylogo": False, "responsive": True})


def plots_page(saved, *, through_step, fit_trial=None, axes=("phi_deg", "psi_deg"),
               fixed_normalized=.5):
    rows = trial_rows(saved)
    latest = max((row["trial_number"] for row in rows), default=0)
    if type(through_step) is not int or not 0 <= through_step <= latest:
        raise ValueError(f"試行番号の上限は 0–{latest} の範囲で指定してください。")
    history = _history_figure({"BO": best_so_far(rows, through_step=through_step)})
    scatter = _scatter_figure(rows, through_step)
    prediction, note = _prediction_figure(saved, through_step, fit_trial, axes, fixed_normalized)
    parts = [_plotly_html(history, first=True, height=350),
             _plotly_html(scatter, first=False, height=530), f"<p>{note}</p>"]
    if prediction is not None:
        parts.append(_plotly_html(prediction, first=False, height=475))
    return {"page": _page(*parts, title="平面切断BOの履歴"),
            "height": 1450 if prediction is not None else 955}


def _selection(saved, trial_number):
    trial = next((trial for trial in saved["trials"] if trial["proposal"]["trial_number"] == trial_number), None)
    if trial is None:
        raise ValueError(f"試行 {trial_number} がありません。")
    result = trial.get("result") or {}
    row = result.get("row")
    if not row:
        raise ValueError(f"試行 {trial_number} に確定比較行がありません。"
                         f" {result.get('reason') or '試行表の進行状態を確認してください。'}")
    return trial, result, row


def _check_paths(run_dir, paths):
    from plane_cut_bayesian_optimization import ensure_inside

    for value in paths:
        if value:
            ensure_inside(run_dir, value)


def candidate_page(saved, *, trial_number, coordinates="design", surface_mode="mid_surface",
                   show_original=True, show_part_targets=True):
    """Create an embeddable renderer from verified NPZ references in an isolated worker."""
    from ipywidgets.embed import dependency_state, embed_snippet
    from inverse_design_batch_visualization import build_integrated_viewer
    from inverse_design_batch_visualization_data import load_saved_references, prepare_scene_data

    _, result, row = _selection(saved, trial_number)
    report_dir = result["references"]["report_dir"]
    _check_paths(saved["run_dir"], [report_dir])
    for ref in row.get("part_references", []):
        _check_paths(saved["run_dir"], [ref.get(key) for key in (
            "artifact_dir", "source_dir", "shape_path", "input_info_path", "reference_target_path",
        )])
    manifest = saved["manifest"]["inspection"]["input_manifest"]
    loaded = load_saved_references(row, report_dir=report_dir, input_manifest=manifest)
    scene = prepare_scene_data(loaded, original_mesh_sha256=manifest["mesh_sha256"],
                               coordinates=coordinates, surface_mode=surface_mode, target_kind="S_input")
    diagnostics = [item.get("message") for item in scene.get("diagnostics", [])]
    diagnostics.extend(
        f"{part['part_id']} · {part.get('reason') or item.get('message')}"
        for part in scene["parts"] for item in part.get("diagnostics", [])
    )
    viewer = None
    # The integrated renderer imports Matplotlib transitively; this function runs in the child.
    # With static widget embedding, notebook controls recreate the scene and its viewer.
    try:
        with redirect_stdout(StringIO()):
            viewer = build_integrated_viewer(
                scene, surface_mode=surface_mode, show_target=show_original,
                part_target_overlay=True, allow_error_color=False, width=960, height=600,
            )
        viewer.part_target_control.value = show_part_targets
        renderer = viewer.viewer.renderer
        snippet = embed_snippet(views=[renderer], state=dependency_state([renderer]), indent=None)
        legend = "　".join(f'<span style="color:{escape(color)}">■</span> {escape(pid)}'
                          for pid, color in viewer.colors.items())
    finally:
        if viewer is not None:
            viewer.close()
    details = "".join(f"<li>{escape(str(message))}</li>" for message in dict.fromkeys(diagnostics) if message)
    if details:
        details = f"<details open><summary>保存形状の診断</summary><ul>{details}</ul></details>"
    label = (f"試行 {trial_number} · {escape(row['candidate_id'])} · {escape(scene['unit'])}。"
             "独立評価したパーツを共通座標に重ねています。")
    return {"page": _page(f"<p>{label}</p>", f"<p>{legend}</p>", snippet, details, title="保存形状の3D"),
            "height": 800 if details else 675}


def export_selected(saved, *, trial_number):
    """Validate and zip one existing SVG selection with the committed evidence."""
    from plane_cut_grid_search_export import export_fabrication_zip

    trial, result, row = _selection(saved, trial_number)
    run = Path(saved["run_dir"])
    output = run / "exports"
    _check_paths(run, [output, result["references"].get("report_dir")])
    if "fabrication_parts" not in row:
        return {"path": None, "fabrication_complete": False,
                "fabrication_reasons": [{"message": "この比較行に固定済みの製作証拠がありません。"}]}
    for part in row["fabrication_parts"]:
        _check_paths(run, [
            *[part.get(key) for key in ("artifact_dir", "adopted_dir", "external_run",
                                        "source_part_dir", "source_run", "prepared_input_info_path")],
            *[entry.get("source_file") for entry in part.get("files", [])],
        ])
    # Candidate rank fields belong to a one-candidate comparison, not to the BO ledger.
    export_row = {key: value for key, value in row.items() if key not in ("observed_rank", "verified_rank")}
    return export_fabrication_zip(export_row, output_root=output, metadata={
        "bo_run_id": saved["manifest"]["run_id"], "bo_trial_number": trial_number,
        "bo_plane": trial["proposal"]["plane"], "accepted_rms": _observed(result),
        "bo_references": result["references"],
        "input_manifest": saved["manifest"]["inspection"]["input_manifest"],
        "evaluation_spec": row.get("evaluation_spec"),
        "design_settings": (row.get("group_signature") or {}).get("numerical_profile"),
    })


def comparison_page(saved, *, budget, ledger_path=None, grid_experiment=None, grid_report=None):
    if ledger_path is not None and (grid_experiment is not None or grid_report is not None):
        raise ValueError("比較台帳、または旧グリッドの実験とレポートの組を指定してください。")
    other = (load_comparison_ledger(ledger_path) if ledger_path is not None else
             inspect_grid_reference(grid_experiment, grid_report))
    comparison = compare_ledgers(comparison_ledger(saved), other, budget=budget)
    if comparison["history"]:
        history = _history_figure(comparison["history"])
        label = "同一条件・同一試行予算" if comparison["comparable"] else "参考比較"
        history.update_layout(title=f"Observedの最良値の推移 · {label}")
        comparison.update(page=_page(_plotly_html(history, first=True, height=430), title=label), height=450)
    return comparison


def isolated_display(run_dir, operation, **options):
    """Keep plotting and native-viewer imports out of the notebook process."""
    from plane_cut_bayesian_optimization import browse_run, ensure_inside, isolated_environment

    saved = browse_run(run_dir)
    run = Path(saved["run_dir"])
    settings = saved["manifest"]["settings"]
    interpreter = settings["campaign_config"]["python_executable"]
    runtime = run / "runtime"
    ensure_inside(run, runtime)
    with tempfile.TemporaryDirectory(prefix="display_", dir=runtime) as scratch:
        env = isolated_environment(Path(scratch), settings["threads"], native=True)
        proc = subprocess.run(
            [interpreter, "-B", str(Path(__file__).resolve()), operation, str(run), json.dumps(options)],
            cwd=scratch, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", check=False, timeout=180,
        )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"表示プロセス終了コード {proc.returncode}")
    message = json.loads(proc.stdout)
    if not message["ok"]:
        raise ValueError(message["message"])
    return message["value"]


def _table_html(rows, title):
    if not rows:
        return f"<p>{escape(title)} · 該当行なし</p>"
    headers = list(dict.fromkeys(key for row in rows for key in row))

    def cell(value):
        if value is None:
            return "—"
        if type(value) is bool:
            return "はい" if value else "いいえ"
        if isinstance(value, (dict, list)):
            return escape(json.dumps(value, ensure_ascii=False))
        return escape(str(value))

    columns = "".join(f"<th scope='col'>{cell(key)}</th>" for key in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='max-width:32rem;overflow-wrap:anywhere;white-space:normal'>"
                         f"{cell(row.get(key))}</td>" for key in headers) + "</tr>"
        for row in rows
    )
    label = escape(title)
    # Keep the table's intrinsic width from expanding the notebook output area.
    return (
        "<details open style='width:100%;max-width:100%;min-width:0;contain:inline-size'>"
        f"<summary>{label}</summary>"
        f"<div role='region' aria-label='{label}' tabindex='0' "
        "style='width:100%;max-width:100%;min-width:0;overflow-x:auto'>"
        "<table style='width:max-content;min-width:100%;max-width:none'>"
        f"<thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div></details>"
    )


def _ranked_trial_rows(rows, *, by_accuracy):
    eligible = sorted((row for row in rows if row["observed"]),
                      key=lambda row: (row["normalized_rms"], row["trial_number"]))
    ranks = {row["trial_number"]: rank for rank, row in enumerate(eligible, 1)}
    if by_accuracy:
        rows = [*eligible, *(row for row in rows if not row["observed"])]
    return [{"精度順位": ranks.get(row["trial_number"]), **row} for row in rows]


def notebook_controls(settings_path):
    """Construct explicit operation controls. No actions run when this is displayed."""
    from IPython.display import HTML, clear_output, display
    import ipywidgets as widgets
    from plane_cut_bayesian_optimization import browse_run, launch_run, preview

    def field(description, **kwargs):
        return widgets.Text(description=description, layout={"width": "100%"}, **kwargs)

    config = field("設定JSON", value=str(settings_path))
    run_dir = field("BO run", placeholder="再開・閲覧するBO runの絶対パス")
    fit_width = {"width": "100%", "max_width": "100%", "min_width": "0"}
    run_output, plot_output, view_output, svg_output, compare_output = (
        widgets.Output(layout=fit_width) for _ in range(5)
    )
    sort_trials = widgets.Dropdown(description="並べ替え", disabled=True, options=[
        ("試行番号順", "trial"), ("精度順（RMSが小さい順）", "accuracy"),
    ], layout={"width": "20em", "max_width": "100%"})
    trial_table = widgets.HTML(layout=fit_width)
    selector = widgets.Dropdown(description="試行・候補", options=[("未選択", None)])
    step = widgets.IntSlider(description="表示上限", min=0, max=0, value=0, continuous_update=False)
    fit_step = widgets.Dropdown(description="GPのfit", options=[("最新", None)])
    section = widgets.Dropdown(description="GP断面", options=[
        ("φ–ψ", ("phi_deg", "psi_deg")), ("φ–u", ("phi_deg", "u")), ("ψ–u", ("psi_deg", "u")),
    ])
    fixed = widgets.Dropdown(description="固定位置", options=[(str(x), x) for x in (.25, .5, .75)], value=.5)
    coordinates = widgets.Dropdown(description="座標", options=[("設計座標", "design"), ("入力座標", "input")])
    surface = widgets.Dropdown(description="表示面", options=[
        ("中央面", "mid_surface"), ("上下膜", "both"), ("上膜", "upper"), ("下膜", "lower"),
    ])
    original = widgets.Checkbox(description="元の未分割目標面", value=True)
    target = widgets.Checkbox(description="切断パーツの目標面", value=True)
    compare_ledger = field("比較台帳", placeholder="Grid／Random台帳の絶対パス")
    grid_experiment = field("旧Grid実験", placeholder="旧グリッドを参照する場合の実験ディレクトリ")
    grid_report = field("旧Gridレポート", placeholder="旧グリッドの確定レポート")
    compare_budget = widgets.BoundedIntText(description="比較試行数", min=1, max=100000, value=20)
    state = {"preview": None, "active_worker": None, "browse": None}

    def show_table(rows, title):
        display(HTML(_table_html(rows, title)))

    def button(label, output, action, *, style=""):
        control = widgets.Button(description=label, button_style=style, layout={"width": "initial"})

        def click(_):
            with output:
                clear_output(wait=True)
                try:
                    action()
                except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
                    print(error)

        control.on_click(click)
        return control

    def show_preview():
        plan = preview(config.value)
        state["preview"] = plan
        settings = plan["settings"]
        packages = (plan["runtime"] or {}).get("packages", {})
        show_table(
            [{"元MSH": settings["original_mesh"], "BO専用出力": settings["output_root"],
              "試行予算": settings["max_attempts"], "初期Sobol": settings["initial_sobol_attempts"],
              "GP開始の最低観測数": settings["min_valid_observations"], "期待パーツ数": settings["target_part_count"],
              "BO Python": settings["runtime_python"], "評価Python": settings["evaluation_python"]}],
            "実行条件",
        )
        show_table([{"BO設定": settings, "実効の計算・評価設定": plan["resolved"]}], "設定の詳細")
        print("BO依存", {name: packages.get(name) for name in ("botorch", "torch", "gpytorch", "numpy")})
        if plan["dependency_errors"]:
            print("BO用Pythonで不足", ", ".join(plan["dependency_errors"]))

    def start(*, resume):
        active = state["active_worker"]
        if active is not None and active["process"].poll() is None:
            raise RuntimeError("このNotebookから起動したBOプロセスが実行中です。")
        shown = state["preview"]
        if shown is None or shown != preview(config.value):
            raise ValueError("現在の設定で Setup / Preview を実行してください。")
        if shown["dependency_errors"]:
            raise ValueError("BO用Pythonの準備が必要です。 " + ", ".join(shown["dependency_errors"]))
        if resume and not run_dir.value.strip():
            raise ValueError("再開するBO runの絶対パスを指定してください。")
        state["active_worker"] = launch_run(config.value, run_dir=run_dir.value.strip() if resume else None)
        run_dir.value = str(state["active_worker"]["run_dir"])

    def update_fits(_=None):
        saved = state["browse"]
        if saved is not None:
            selected = fit_step.value
            fits = prediction_choices(saved, through_step=step.value)
            fit_step.options = [("最新", None), *[(str(number), number) for number, _ in fits]]
            if selected in dict(fits):
                fit_step.value = selected

    def update_trial_table(_=None):
        saved = state["browse"]
        if saved is None:
            return
        rows = _ranked_trial_rows(trial_rows(saved), by_accuracy=sort_trials.value == "accuracy")
        selected = selector.value
        selector.options = [("未選択", None), *[
            (f"{row['trial_number']} · {row['candidate_id'] or row['geometry'] or row['state']}", row["trial_number"])
            for row in rows
        ]]
        selector.value = selected
        trial_table.value = _table_html(rows, "全試行の台帳")

    def browse():
        for output in (plot_output, view_output, svg_output, compare_output):
            output.clear_output()
        state["browse"] = None
        selector.options = [("未選択", None)]
        trial_table.value = ""
        sort_trials.disabled = True
        saved = browse_run(run_dir.value.strip())
        state["browse"] = saved
        rows = trial_rows(saved)
        step.max = max((row["trial_number"] for row in rows if row["committed"]), default=0)
        step.value = step.max
        config = saved["manifest"].get("settings", {})
        slices = config.get("prediction_slices", [.25, .5, .75])
        fixed.options = [(str(x), x) for x in slices]
        fixed.value = min(slices, key=lambda value: abs(value - .5))
        update_fits()
        show_table([saved["checkpoint"]], "チェックポイント")
        if saved["manifest"].get("training_policy") == "worst_observed_rms":
            print("normalized_rms は観測RMSです。gp_training_rms は現在の確定試行から作る学習用RMSです。"
                  " gp_training_imputed が「はい」の行には、現在の最大観測RMSを表示します。")
        sort_trials.disabled = not rows
        update_trial_table()

    def show_page(operation, title, **options):
        saved = state["browse"]
        if saved is None:
            raise ValueError("Browse results でBO runを選択してください。")
        value = isolated_display(saved["run_dir"], operation, **options)
        if "page" in value:
            display(HTML(iframe_html(value["page"], title=title, height=value["height"])))
        return value

    def show_plots():
        show_page("plots", "BO履歴・パラメータ・GP断面", through_step=step.value,
                  fit_trial=fit_step.value, axes=section.value, fixed_normalized=fixed.value)

    def chosen():
        if selector.value is None:
            raise ValueError("対象の試行・候補を明示的に選択してください。")
        return selector.value

    def show_candidate():
        show_page("candidate", "選択候補の保存形状", trial_number=chosen(), coordinates=coordinates.value,
                  surface_mode=surface.value, show_original=original.value, show_part_targets=target.value)

    def export():
        result = show_page("export", "SVG ZIP", trial_number=chosen())
        if result["path"]:
            print("SVG ZIP", result["path"])
        else:
            show_table(result["fabrication_reasons"], "製作用SVGを出力できない理由")

    def show_comparison():
        selection = {"budget": compare_budget.value}
        if compare_ledger.value.strip():
            selection["ledger_path"] = compare_ledger.value.strip()
        elif grid_experiment.value.strip() and grid_report.value.strip():
            selection.update(grid_experiment=grid_experiment.value.strip(), grid_report=grid_report.value.strip())
        else:
            raise ValueError("比較台帳または旧Gridの実験と確定レポートを指定してください。")
        compared = show_page("comparison", "手法比較", **selection)
        print("同一条件・同一試行予算の比較" if compared["comparable"] else "参考比較")
        if not compared["complete_history"]:
            print("指定予算までの確定試行履歴が両手法に揃っていません。")
        show_table(compared["differences"], "不一致・未確認条件")
        show_table(compared["summaries"], "試行・費用集計")

    step.observe(update_fits, names="value")
    sort_trials.observe(update_trial_table, names="value")
    return widgets.VBox([
        config, run_dir,
        widgets.HBox([button("Setup / Preview", run_output, show_preview),
                      button("Run", run_output, lambda: start(resume=False), style="primary"),
                      button("Resume", run_output, lambda: start(resume=True)),
                      button("Browse results", run_output, browse)]),
        run_output, sort_trials, trial_table,
        widgets.HBox([step, fit_step, section, fixed], layout={"flex_flow": "row wrap"}),
        button("履歴・断面を表示", plot_output, show_plots), plot_output,
        widgets.HBox([selector, coordinates, surface], layout={"flex_flow": "row wrap"}),
        widgets.HBox([original, target]),
        widgets.HBox([button("選択候補の3Dを表示", view_output, show_candidate),
                      button("Export selected", svg_output, export)]), view_output, svg_output,
        compare_ledger, grid_experiment, grid_report, compare_budget,
        button("保存済み結果を比較", compare_output, show_comparison), compare_output,
    ], layout=fit_width)

def _main():
    from plane_cut_bayesian_optimization import browse_run

    operations = {"plots": plots_page, "candidate": candidate_page, "export": export_selected,
                  "comparison": comparison_page}
    operation, run_dir, options = sys.argv[1:]
    try:
        saved = browse_run(run_dir)
        value = operations[operation](saved, **json.loads(options))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
        print(json.dumps({"ok": False, "message": str(error)}, ensure_ascii=False))
    else:
        print(json.dumps({"ok": True, "value": value}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    _main()
