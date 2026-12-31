"""Saved-only notebook views and explicit fabrication export for plane-cut BO."""
from __future__ import annotations

from contextlib import redirect_stdout
from html import escape
from io import StringIO
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

_AXIS = {"phi_deg": "方位角 φ（度）", "psi_deg": "仰角 ψ（度）", "u": "投影内の相対位置 u"}
_SYMBOL = dict(zip(_AXIS, ("φ", "ψ", "u")))
_FINAL_BO_FIT = "final_bo"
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


def _saved_settings(saved):
    return (saved.get("manifest") or {}).get("settings") or {}


def _fixed_label(values):
    return " · ".join(f"{_SYMBOL[name]} = {values[name]:g}{'°' if name.endswith('_deg') else ''}"
                      for name in _AXIS if name in values)


def trial_rows(saved):
    """Use the adopted objective and preserve pending, rejected and failed rows."""
    rows = []
    parameters = _saved_settings(saved).get("fixed_parameters") or {}
    uses_imputation = (len(parameters) < len(_AXIS)
                       and (saved.get("manifest") or {}).get("training_policy") == "worst_observed_rms")
    if uses_imputation:
        from plane_cut_bayesian_optimization import training_observations

        gp_targets = {item["trial_number"]: item
                      for item in training_observations(saved["trials"], use_raw=bool(parameters))}
    checkpoint = saved.get("checkpoint") or {}
    status = checkpoint.get("status")
    running_trials = set(checkpoint.get("running_trials") or ()) if status == "running" else set()
    for trial in saved["trials"]:
        proposal, result = trial["proposal"], trial["result"]
        plane = proposal.get("plane") or {}
        angles = {**(plane.get("raw") or {}), **parameters} if parameters else plane.get("canonical") or {}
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
        batch = {key: proposal[key] for key in ("batch_number", "batch_position", "batch_size") if key in proposal}
        stage = {key: proposal[key] for key in ("stage", "region_id", "grid_level", "mh_step", "mh_start_trial")
                 if key in proposal}
        if status in ("interrupted", "blocked"):
            pending_status = status
        elif batch:
            pending_status = "running" if proposal["trial_number"] in running_trials else "queued"
        else:
            pending_status = "pending"
        rows.append({
            "trial_number": proposal["trial_number"],
            **stage,
            **batch,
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
    settings = _saved_settings(saved)
    campaign = inspection.get("resolved_campaign_config") or {}
    bounds = settings.get("u_bounds")
    domain = {"phi_deg": [0, 360], "psi_deg": [0, 90], "u": bounds,
              "symmetry": "upper_hemisphere"} if bounds is not None else None
    if domain is not None and settings.get("fixed_parameters"):
        domain["fixed_parameters"] = settings["fixed_parameters"]
    return {
        "original_mesh_sha256": input_manifest.get("mesh_sha256"),
        "common_transform": input_manifest.get("common_transform"),
        "domain": domain,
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
    config = _saved_settings(saved)
    all_fixed = len(config.get("fixed_parameters") or {}) == len(_AXIS)
    batch_size = config.get("batch_size", 1)
    acquisition = "qLogEI" if batch_size > 1 else "LogEI"
    grid_budget = (config.get("local_grid") or {}).get("max_attempts", 0)
    mh_budget = (config.get("mh") or {}).get("max_attempts", 0)
    budget = config.get("max_attempts")
    algorithm = "fixed parameters" if all_fixed else f"scrambled Sobol, SingleTaskGP, {acquisition}"
    if grid_budget:
        algorithm += ", automatically selected local grid"
    if mh_budget:
        algorithm += ", independent-proposal Metropolis–Hastings"
    return {
        "schema_version": 1,
        "method": "BO + Grid" if grid_budget else "BO + MH" if mh_budget else "BO",
        "run": str(saved["run_dir"]),
        "conditions": _resolved_comparison_conditions(saved),
        "declaration": {"seed": config.get("seed"),
                        "budget": budget + grid_budget + mh_budget if budget is not None else None,
                        "initial_sobol_attempts": config.get("initial_sobol_attempts"),
                        "batch_size": batch_size, "parallel_candidates": config.get("parallel_candidates", 1),
                        "training_policy": saved["manifest"].get("training_policy"),
                        "algorithm": algorithm},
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


def inspect_grid_reference(experiment_dir, report_path, *, allow_relocation=False):
    """Inspect an explicitly supplied committed legacy report without inferring trial order."""
    from plane_cut_grid_search import load_grid_report

    experiment, report_path = (Path(value).expanduser() for value in (experiment_dir, report_path))
    if not experiment.is_absolute() or not report_path.is_absolute():
        raise ValueError("旧グリッドの実験と確定レポートを、どちらも絶対パスで指定してください。")
    report = load_grid_report(experiment, report_path, allow_relocation=allow_relocation)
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


def _bo_batch_figure(rows, through_step):
    """Show the observed partition objective at the end of each BO batch."""
    import plotly.graph_objects as go

    batches = {}
    for row in rows:
        if (row.get("stage", "bo") == "bo" and row["committed"]
                and row["trial_number"] <= through_step and "batch_number" in row):
            batches.setdefault(row["batch_number"], []).append(row)

    numbers = sorted(batches)
    best, history = None, []
    for number in numbers:
        for row in batches[number]:
            if row["observed"] and (best is None or row["normalized_rms"] < best):
                best = row["normalized_rms"]
        history.append(best)

    measured = [row for number in numbers for row in batches[number] if row["observed"]]
    figure = go.Figure()
    figure.add_scatter(
        x=[row["batch_number"] for row in measured], y=[row["normalized_rms"] for row in measured],
        customdata=[row["trial_number"] for row in measured], mode="markers",
        marker={"color": "#df762b", "size": 8}, name="各候補の実測RMS",
        hovertemplate="バッチ %{x} · 試行 %{customdata}<br>全体RMS %{y:.8g}<extra></extra>",
    )
    figure.add_scatter(
        x=numbers, y=history, mode="lines+markers", connectgaps=False,
        line={"color": "#155c9c", "width": 2}, marker={"symbol": "circle-open", "size": 13},
        name="その時点までの最良RMS",
        hovertemplate="バッチ %{x}<br>最良の全体RMS %{y:.8g}<extra></extra>",
    )
    figure.update_layout(
        title="BOのバッチごとの全体RMSの推移", template="plotly_white",
        xaxis={"title": "BOバッチ番号", "dtick": 1, "range": [.5, max(numbers, default=1) + .5]},
        yaxis={"title": "全体の正規化RMS"}, legend={"orientation": "h"},
    )
    if not measured:
        figure.add_annotation(text="表示範囲にObserved適格なBO候補がありません。",
                              x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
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
    styles = [
        ("Verified", "diamond", lambda row: row["verified"]),
        ("Observed（暫定）", "circle", lambda row: row["observed"] and not row["verified"]),
        ("Observed非適格", "x", lambda row: not row["observed"]),
    ]
    phases = [("BO", "bo"), ("MH", "mh")] if any(row.get("stage") == "mh" for row in plottable) else [("", None)]
    groups = [(" ".join(filter(None, (phase, label))), symbol,
               [row for row in plottable if predicate(row) and (stage is None or row.get("stage", "bo") == stage)])
              for phase, stage in phases for label, symbol, predicate in styles]
    for label, symbol, group in groups:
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
        coloraxis={"colorscale": "Jet", "cmin": low, "cmax": high, "colorbar": {"title": "正規化RMS"}},
        scene={f"{axis}axis": {"title": label} for axis, label in zip("xyz", _AXIS.values())},
        legend={"orientation": "h"},
    )
    if len(plottable) < len(visible):
        figure.add_annotation(text=f"座標を取得できなかった {len(visible) - len(plottable)} 件は試行表に表示。",
                              x=0, y=0, xref="paper", yref="paper", showarrow=False)
    return figure


def prediction_choices(saved, *, through_step):
    """List saved fits that were produced no later than the selected trial."""
    choices = [
        (trial["proposal"]["trial_number"], trial["proposal"]["predictions"])
        for trial in saved["trials"]
        if trial["proposal"].get("predictions")
        and trial["proposal"]["predictions"]["fit_through_trial"] <= through_step
    ]
    final_fit = (saved.get("grid") or saved.get("mh") or {}).get("final_fit") or {}
    prediction = final_fit.get("predictions")
    if prediction and prediction["fit_through_trial"] <= through_step:
        choices.append((_FINAL_BO_FIT, prediction))
    return choices


def _log_ei_surface(section, acquisition):
    """Reconstruct BoTorch's analytic LogEI from the saved marginal moments."""
    if (not isinstance(acquisition, dict) or acquisition.get("type") != "LogExpectedImprovement"
            or acquisition.get("q") != 1
            or acquisition.get("maximize") is not True or not _finite_number(acquisition.get("best_f"))):
        return None

    import numpy as np

    try:
        from scipy.special import erfc, erfcx

        mean = np.asarray(section["mean_rms"], dtype=np.float64)
        std = np.asarray(section["std_rms"], dtype=np.float64)
    except (ImportError, TypeError, ValueError, OverflowError):
        return None
    shape = (len(section["x_values"]),)
    if "y_values" in section:
        shape = (len(section["y_values"]), *shape)
    if (mean.shape != shape or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0)):
        return None

    # The fitted objective is -RMS. BoTorch floors the posterior variance at 1e-12.
    sigma = np.maximum(std, 1e-6)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        improvement = (-mean - acquisition["best_f"]) / sigma
        log_density = -0.5 * np.square(improvement) - 0.5 * math.log(2 * math.pi)
        log_scaled_ei = np.empty_like(improvement)
        direct = improvement > -1
        z = improvement[direct]
        log_scaled_ei[direct] = np.log(np.exp(log_density[direct]) + 0.5 * z * erfc((-2**-0.5) * z))

        # In the negative tail the two terms of EI nearly cancel. Evaluate the
        # difference in log space, then use its leading asymptote in the far tail.
        tail = ~direct & (improvement > -1e6)
        t = -improvement[tail]
        log_ratio = np.log(t * erfcx(2**-0.5 * t)) + 0.5 * math.log(math.pi / 2)
        log_scaled_ei[tail] = log_density[tail] + np.log(-np.expm1(log_ratio))
        far_tail = ~(direct | tail)
        log_scaled_ei[far_tail] = log_density[far_tail] - 2 * np.log(-improvement[far_tail])
        values = log_scaled_ei + np.log(sigma)
    return values.tolist() if np.isfinite(values).all() else None


def _training_points(trained, trials, bounds, fixed_parameters):
    points = []
    for item in trained:
        trial = trials[item["trial_number"]]
        unit = item.get("unit")
        if bounds is not None and unit is not None:
            low, high = bounds
            coords = {"phi_deg": 360 * unit[0], "psi_deg": 90 * unit[1], "u": low + (high - low) * unit[2]}
        else:
            plane = trial["proposal"].get("plane") or {}
            coords = plane.get("raw" if fixed_parameters else "canonical") or {}
        coords = {**coords, **fixed_parameters}
        if not all(_finite_number(coords.get(name)) for name in _AXIS):
            continue
        imputed = item.get("imputed") is True
        rms = item.get("normalized_rms")
        if rms is None and not imputed:
            rms = _observed(trial.get("result") or {})
        if _finite_number(rms):
            points.append((item["trial_number"], coords, rms, imputed))
    return points


def _prediction_surfaces(selected, series, points, title):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    x_axis, y_axis, fixed = (selected[key] for key in ("x_name", "y_name", "fixed_name"))
    fixed_value = selected["fixed_value"]
    x_values, y_values = selected["x_values"], selected["y_values"]
    groups = {}
    for number, coords, rms, imputed in points:
        on_slice = math.isclose(coords[fixed], fixed_value, rel_tol=0, abs_tol=1e-10)
        groups.setdefault((imputed, on_slice), []).append((number, coords, rms))
    cells = ((1, 1), (1, 2), (2, 1), (2, 2))
    two_rows = len(series) > 2
    figure = make_subplots(
        rows=2 if two_rows else 1, cols=2,
        specs=[[{}, {}], [{}, {} if len(series) == 4 else None]] if two_rows else [[{}, {}]],
        horizontal_spacing=.21, vertical_spacing=.19,
        subplot_titles=[label for label, _ in series],
    )
    for (row, col), (label, values) in zip(cells, series):
        cell = figure.get_subplot(row, col)
        bottom, top = cell.yaxis.domain
        figure.add_trace(go.Heatmap(
            x=x_values, y=y_values, z=values, colorscale="Jet",
            colorbar={"x": cell.xaxis.domain[1] + .01, "xpad": 0, "thickness": 12,
                      "y": (top + bottom) / 2, "len": .9 * (top - bottom)},
            hovertemplate=f"%{{x}} · %{{y}} · {label} %{{z:.5g}}<extra></extra>",
        ), row=row, col=col)
        for (imputed, on_slice), points in sorted(groups.items()):
            kind = "補完RMS" if imputed else "観測RMS"
            location = "断面上" if on_slice else "断面外（投影）"
            symbol = "x" if imputed else "diamond"
            figure.add_trace(go.Scatter(
                x=[coords[x_axis] for _, coords, _ in points], y=[coords[y_axis] for _, coords, _ in points], mode="markers",
                marker={"symbol": symbol if on_slice else symbol + "-open", "size": 9,
                        "color": "#ff9e38" if imputed else "white",
                        "line": {"color": "#182237", "width": 1.3}},
                name=f"{kind} · {location}", showlegend=(row, col) == (1, 1),
                text=[f"試行 {number} · {kind} {rms:.5g} · {_AXIS[fixed]} {coords[fixed]:.5g}"
                      for number, coords, rms in points],
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            ), row=row, col=col)
        figure.update_xaxes(title_text=_AXIS[x_axis], row=row, col=col)
        figure.update_yaxes(title_text=_AXIS[y_axis], row=row, col=col)
    figure.update_layout(title=title,
                         height=800 if two_rows else 475, template="plotly_white", legend={"orientation": "h"})
    return figure


def _prediction_curves(curve, series, points, title):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    x_axis = curve["x_name"]
    figure = make_subplots(rows=len(series), cols=1, shared_xaxes=True, vertical_spacing=.08)
    for row, (label, values) in enumerate(series, 1):
        figure.add_trace(go.Scatter(
            x=curve["x_values"], y=values, mode="lines", name=label, showlegend=False,
            hovertemplate=f"%{{x:.5g}} · {label} %{{y:.5g}}<extra></extra>",
        ), row=row, col=1)
        figure.update_yaxes(title_text=label, row=row, col=1)
    for imputed, symbol, color, label in [(False, "diamond", "#182237", "観測RMS"),
                                           (True, "x", "#e07116", "補完RMS")]:
        samples = [point for point in points if point[3] == imputed]
        if samples:
            figure.add_trace(go.Scatter(
                x=[coords[x_axis] for _, coords, _, _ in samples],
                y=[rms for _, _, rms, _ in samples], mode="markers", name=label,
                marker={"symbol": symbol, "size": 9, "color": color},
                text=[f"試行 {number}" for number, _, _, _ in samples],
                hovertemplate="%{text} · %{x:.5g} · %{y:.5g}<extra>%{fullData.name}</extra>",
            ), row=1, col=1)
    figure.update_xaxes(title_text=_AXIS[x_axis], row=len(series), col=1)
    figure.update_layout(title=title, height=300 + 145 * len(series), template="plotly_white",
                         legend={"orientation": "h"})
    return figure


def _prediction_figure(saved, through_step, fit_trial, axes, fixed_normalized):
    settings = _saved_settings(saved)
    fixed_parameters = settings.get("fixed_parameters") or {}
    if len(fixed_parameters) == len(_AXIS):
        return None, "全パラメータを固定したため、指定した平面を1回評価します。"
    choices = dict(prediction_choices(saved, through_step=through_step))
    if not choices:
        latest = next((trial["proposal"] for trial in reversed(saved["trials"])
                       if trial["proposal"]["trial_number"] <= through_step), {})
        model = latest.get("model") or {}
        reason = model.get("fit_reason") or latest.get("proposal_source")
        note = f"（直近の記録 {escape(str(reason))}）" if reason else ""
        return None, f"表示範囲に保存されたGP予測がありません。学習点不足やfitの状態は試行記録から確認できます。{note}"
    fit_trial = next(reversed(choices)) if fit_trial is None else fit_trial
    if fit_trial not in choices:
        return None, "選択した番号に保存済みGP予測はありません。"
    prediction = choices[fit_trial]
    fixed_parameters = prediction.get("fixed_parameters") or fixed_parameters
    curve = prediction.get("curve")
    sections = prediction.get("sections", [])
    if curve is not None:
        selected = curve
        fixed_parameters = curve["fixed_parameters"]
        heading = _fixed_label(fixed_parameters)
    else:
        selected = next((section for section in sections if fixed_parameters or (
            (section["x_name"], section["y_name"]) == tuple(axes)
            and section["fixed_normalized"] == fixed_normalized)), None)
        if selected is None:
            return None, "選択した断面の予測配列は保存されていません。"
        heading = _fixed_label({selected["fixed_name"]: selected["fixed_value"]})
    trials = {trial["proposal"]["trial_number"]: trial for trial in saved["trials"]}
    if fit_trial == _FINAL_BO_FIT:
        model = (saved.get("grid") or saved.get("mh"))["final_fit"].get("model") or {}
    else:
        model = trials[fit_trial]["proposal"].get("model") or {}
    log_ei = _log_ei_surface(selected, model.get("log_ei") or {})
    trained = model.get("training_observations", [])
    points = _training_points(trained, trials, settings.get("u_bounds"), fixed_parameters)
    series = [("RMSの予測平均", selected["mean_rms"]), ("潜在関数の標準偏差", selected["std_rms"])]
    batched = settings.get("batch_size", 1) > 1
    if log_ei is not None:
        series.append(("候補1点のLogEI" if batched else "獲得関数（LogEI）", log_ei))
    label = ""
    if fit_trial == _FINAL_BO_FIT:
        label = "MH候補選定時 · " if saved.get("mh") else "グリッド範囲選定時 · "
        if saved.get("mh") and curve is None and saved["mh"].get("rms_scale") is not None:
            scale, center = saved["mh"]["rms_scale"], saved["mh"]["rms_center"]
            log_density = [[(center - rms) / scale if scale else 0.0 for rms in row]
                            for row in selected["mean_rms"]]
            series.append(("MHの対数密度（正規化定数を除く）", log_density))
    title = f"{heading} · {label}試行 {prediction['fit_through_trial']} までの学習"
    figure = (_prediction_curves(selected, series, points, title) if curve is not None
              else _prediction_surfaces(selected, series, points, title))
    imputed_count = prediction.get("imputed_count", sum(item.get("imputed") is True for item in trained))
    observed_count = prediction.get("observed_count", prediction["observation_count"] - imputed_count)
    note = f"学習観測 {observed_count} 件"
    if (saved.get("manifest") or {}).get("training_policy") == "observed_only":
        note += "（有効な実測RMSのみ）"
    elif "imputed_count" in prediction or imputed_count:
        note += f"、補完した学習点 {imputed_count} 件"
    note += f"。 モデル参照 {escape(str(prediction['model_ref']))}。"
    if log_ei is None:
        note += " LogEIは保存情報から復元できません。"
    elif batched:
        note += " LogEIの図は候補1点の値です。バッチ提案の qLogEI は候補の組に対する値です。"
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
    stage = _saved_settings(saved)
    method = "BO + MH" if stage.get("mh") is not None else (
        "BO + グリッド" if any(row.get("stage") == "grid" for row in rows) else "BO")
    history = _history_figure({method: best_so_far(rows, through_step=through_step)})
    scatter = _scatter_figure(rows, through_step)
    prediction, note = _prediction_figure(saved, through_step, fit_trial, axes, fixed_normalized)
    parts = [_plotly_html(history, first=True, height=350)]
    height = 955
    recursive_mh = stage.get("mh") is not None and "recursive" in stage
    if recursive_mh:
        parts.append(_plotly_html(_bo_batch_figure(rows, through_step), first=False, height=350))
        height += 350
    parts.append(_plotly_html(scatter, first=False, height=530))
    if recursive_mh:
        mh_rows = [row for row in rows if row.get("stage") == "mh" and row["committed"]
                   and row["trial_number"] <= through_step]
        if mh_rows:
            mh_scatter = _scatter_figure(mh_rows, through_step)
            mh_scatter.update_layout(title=f"MHのみの切断面のパラメータ空間 · 試行 {through_step} まで")
            parts.append(_plotly_html(mh_scatter, first=False, height=530))
            height += 530
        else:
            parts.append("<p>表示範囲に確定済みのMH候補がありません。</p>")
            height += 50
    parts.append(f"<p>{note}</p>")
    if prediction is not None:
        parts.append(_plotly_html(prediction, first=False, height=prediction.layout.height))
        height += prediction.layout.height + 20
    return {"page": _page(*parts, title="平面切断BOの履歴"), "height": height}


def _grid_points(rows, region_id=None):
    return [row for row in rows if row.get("stage") == "grid"
            and (region_id is None or row.get("region_id") == region_id)
            and all(_finite_number(row[key]) for key in _AXIS)]


def _grid_slices(rows, region_id=None):
    # Collapse equivalent displayed values that differ only by floating-point conversion.
    counts = {}
    for row in _grid_points(rows, region_id):
        u = round(row["u"], 12)
        counts[u] = counts.get(u, 0) + 1
    return counts


def _region_rectangles(regions, u, region_id):
    """Project stored outer bounds onto the active slice, splitting the azimuth seam."""
    rectangles = []
    for region in regions:
        if region_id is not None and region.get("region_id") != region_id:
            continue
        bounds = region.get("bounds") or {}
        if not all(isinstance(bounds.get(axis), (list, tuple)) and len(bounds[axis]) == 2
                   and all(_finite_number(v) for v in bounds[axis]) for axis in _AXIS):
            continue
        if not bounds["u"][0] - 1e-10 <= u <= bounds["u"][1] + 1e-10:
            continue
        lower, upper = bounds["phi_deg"]
        first, last = lower % 360, lower % 360 + upper - lower
        intervals = ([(0, 360)] if upper - lower >= 360 else
                     [(first, 360), (0, last - 360)] if last > 360 else [(first, last)])
        rectangles.extend((x0, x1, *bounds["psi_deg"]) for x0, x1 in intervals)
    return rectangles


def _grid_map(saved, *, region_id=None, u=None, show_bo=True):
    import plotly.graph_objects as go
    from plane_cut_grid_search_visualization import _color_axis

    plan = saved.get("grid") or {}
    regions = plan.get("regions") or []
    rows = trial_rows(saved)
    counts = _grid_slices(rows, region_id)
    if not counts:
        return None
    if u is None:
        u = max(sorted(counts), key=counts.get)
    if not _finite_number(u) or round(u, 12) not in counts:
        raise ValueError("保存済みグリッドにある u の断面を指定してください。")
    u = round(u, 12)
    selected = [row for row in _grid_points(rows, region_id) if round(row["u"], 12) == u]
    measured = [row for row in selected if row["observed"]]
    failed = [row for row in selected if row["committed"] and not row["observed"]]
    unmeasured = [row for row in selected if not row["committed"]]
    boxes = _region_rectangles(regions, u, region_id)
    xs = sorted({row["phi_deg"] for row in selected})
    ys = sorted({row["psi_deg"] for row in selected})
    figure = go.Figure()

    def hover(row):
        rms = row["normalized_rms"]
        diagnostic = "<br>".join(escape(str(reason)) for reason in row["reasons"])
        return (f"試行 {row['trial_number']} · φ {row['phi_deg']:.9g}° · ψ {row['psi_deg']:.9g}° · u {row['u']:.9g}"
                + (f"<br>実測RMS {rms:.9g}" if rms is not None else "")
                + (f"<br>{diagnostic}" if diagnostic else ""))

    def points(group, name, marker):
        if group:
            figure.add_scatter(x=[row["phi_deg"] for row in group], y=[row["psi_deg"] for row in group],
                               mode="markers", name=name, marker=marker, text=[hover(row) for row in group],
                               hovertemplate="%{text}<extra>%{fullData.name}</extra>")

    # Very sparse adaptive grids can have a large Cartesian product of coordinates.
    # Their colored measured samples still render with the same scale.
    if measured and len(xs) * len(ys) <= 100_000:
        x_key, y_key = ({value: index for index, value in enumerate(axis)} for axis in (xs, ys))
        z = [[None] * len(xs) for _ in ys]
        sample_labels = [[None] * len(xs) for _ in ys]
        for row in measured:
            x, y = x_key[row["phi_deg"]], y_key[row["psi_deg"]]
            z[y][x], sample_labels[y][x] = row["normalized_rms"], hover(row)
        figure.add_heatmap(x=xs, y=ys, z=z, text=sample_labels, coloraxis="coloraxis",
                           connectgaps=False, zsmooth=False, hoverongaps=False, opacity=.7,
                           hovertemplate="%{text}<extra></extra>")
    points(measured, "グリッド実測RMS", {"symbol": "square", "size": 8,
           "color": [row["normalized_rms"] for row in measured], "coloraxis": "coloraxis",
           "line": {"color": "#253343", "width": .8}})
    points(failed, "評価失敗・Observed非適格", {"symbol": "x", "size": 10, "color": "#ad301e"})
    points(unmeasured, "未確定・未評価", {"symbol": "circle-open", "size": 9, "color": "#606c79"})
    if show_bo:
        bo = [row for row in rows if row.get("stage", "bo") == "bo" and row["observed"]
              and all(_finite_number(row[key]) for key in _AXIS)
              and (region_id is None or any(x0 <= row["phi_deg"] <= x1 and y0 <= row["psi_deg"] <= y1
                                            for x0, x1, y0, y1 in boxes))]
        on_slice = [row for row in bo if round(row["u"], 12) == u]
        off_slice = [row for row in bo if round(row["u"], 12) != u]
        points(on_slice, "BO実測点（断面上）", {"symbol": "diamond-open", "size": 10, "color": "#152c41"})
        points(off_slice, "BO実測点（断面外から投影）", {"symbol": "diamond-open", "size": 8, "color": "#879eb0"})
    for x0, x1, y0, y1 in boxes:
        figure.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                         line={"color": "#3d5068", "width": 1.4, "dash": "dot"}, layer="above")
    label = "全エリア" if region_id is None else f"エリア {region_id}"
    all_grid_rms = [row["normalized_rms"] for row in rows if row.get("stage") == "grid" and row["observed"]]
    figure.update_layout(title=f"グリッドの実測RMS · {label} · u = {u:.9g}", height=590,
                         xaxis={"title": _AXIS["phi_deg"], "range": [0, 360]} if region_id is None else
                               {"title": _AXIS["phi_deg"]},
                         yaxis={"title": _AXIS["psi_deg"], "range": [0, 90]} if region_id is None else
                               {"title": _AXIS["psi_deg"]},
                         coloraxis=_color_axis(all_grid_rms), template="plotly_white", legend={"orientation": "h"},
                         meta={"region_id": region_id, "u": u, "measured": len(measured), "failed": len(failed),
                               "unmeasured": len(unmeasured)})
    return figure


def grid_results_page(saved, *, region_id=None, u=None, show_bo=True):
    """Display individual grid evaluations and the saved search enclosure on a u slice."""
    figure = _grid_map(saved, region_id=region_id, u=u, show_bo=show_bo)
    title = "グリッドの実測RMS"
    if figure is None:
        return {"page": _page("<p>表示できるグリッド試行はありません。</p>", title=title), "height": 90}
    counts = figure.layout.meta
    note = (f"<p>断面内の実測 {counts['measured']} 件 · 非適格 {counts['failed']} 件 · "
            f"未確定 {counts['unmeasured']} 件。点線は選択エリアの外接範囲です。"
            " 色はグリッドの全実測結果で共通です。空白は実測RMSがない位置です。</p>")
    return {"page": _page(note, _plotly_html(figure, first=True, height=figure.layout.height), title=title),
            "height": figure.layout.height + 65}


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
            "artifact_dir", "source_dir", "shape_path", "input_info_path", "input_target_path",
            "design_target_path", "reference_target_path", "status_path", "pipeline_result_path",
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


def export_selected(saved, *, trial_number, output_root=None):
    """Validate and zip one existing SVG selection with the committed evidence."""
    from plane_cut_grid_search_export import export_fabrication_zip

    trial, result, row = _selection(saved, trial_number)
    run = Path(saved["run_dir"])
    archive = "recorded_run_dir" in saved
    if output_root is None and not archive:
        output = run / "exports"
        _check_paths(run, [output])
    else:
        sibling = run.with_name(f"{run.name}_exports")
        output = Path(output_root) if output_root is not None else sibling
        if output != sibling:
            raise ValueError("書き出し先は保存済みBOフォルダと並ぶ専用フォルダを指定してください。")
        _check_paths(run.parent, [output])
    _check_paths(run, [result["references"].get("report_dir")])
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
    relocation = {"source_relocation": (saved["recorded_run_dir"], run)} if archive else {}
    return export_fabrication_zip(export_row, output_root=output, **relocation, metadata={
        "bo_run_id": saved["manifest"]["run_id"], "bo_trial_number": trial_number,
        "bo_plane": trial["proposal"]["plane"], "accepted_rms": _observed(result),
        "bo_references": result["references"],
        "input_manifest": saved["manifest"]["inspection"]["input_manifest"],
        "evaluation_spec": row.get("evaluation_spec"),
        "design_settings": (row.get("group_signature") or {}).get("numerical_profile"),
    })


def comparison_page(saved, *, budget, ledger_path=None, grid_experiment=None, grid_report=None,
                    allow_grid_relocation=False):
    if ledger_path is not None and (grid_experiment is not None or grid_report is not None):
        raise ValueError("比較台帳、または旧グリッドの実験とレポートの組を指定してください。")
    other = (load_comparison_ledger(ledger_path) if ledger_path is not None else
             inspect_grid_reference(grid_experiment, grid_report, allow_relocation=allow_grid_relocation))
    comparison = compare_ledgers(comparison_ledger(saved), other, budget=budget)
    if comparison["history"]:
        history = _history_figure(comparison["history"])
        label = "同一条件・同一試行予算" if comparison["comparable"] else "参考比較"
        history.update_layout(title=f"Observedの最良値の推移 · {label}")
        comparison.update(page=_page(_plotly_html(history, first=True, height=430), title=label), height=450)
    return comparison


def isolated_display(run_dir, operation, **options):
    """Keep plotting and native-viewer imports out of the notebook process."""
    from plane_cut_bayesian_optimization import browse_run, ensure_inside

    saved = browse_run(run_dir)
    run = Path(saved["run_dir"])
    settings = saved["manifest"]["settings"]
    interpreter = settings["campaign_config"]["python_executable"]
    runtime = run / "runtime"
    ensure_inside(run, runtime)
    args = [operation, str(run), json.dumps(options)]
    return _display_worker(interpreter, args, runtime, settings["threads"])


def isolated_archive_display(run_dir, operation, *, original_mesh=None, **options):
    """Use the local Jupyter Python and leave the downloaded run read-only."""
    # The child opens and validates the downloaded archive. Keep even temporary
    # configuration and bytecode away from the download and HPC runner paths.
    args = ["--archive", operation, str(run_dir), json.dumps({
        "original_mesh": str(original_mesh) if original_mesh is not None else None,
        "options": options,
    })]
    return _display_worker(sys.executable, args, Path("/tmp").resolve(), 1)


def _display_worker(interpreter, args, runtime, threads):
    from plane_cut_bayesian_optimization_state import isolated_environment

    with tempfile.TemporaryDirectory(prefix="display_", dir=runtime) as scratch:
        env = isolated_environment(Path(scratch), threads, native=True)
        proc = subprocess.run(
            [interpreter, "-B", str(Path(__file__).resolve()), *args],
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


def _prediction_options(settings):
    parameters = settings.get("fixed_parameters") or {}
    free = tuple(name for name in _AXIS if name not in parameters)
    if not parameters:
        choices = [("φ–ψ", ("phi_deg", "psi_deg")), ("φ–u", ("phi_deg", "u")), ("ψ–u", ("psi_deg", "u"))]
        slices = settings.get("prediction_slices", [.25, .5, .75])
        return choices, [(str(value), value) for value in slices]
    axis_label = "–".join(_SYMBOL[name] for name in free) or "全変数固定"
    return [(axis_label, free)], [(_fixed_label(parameters), None)]


def notebook_controls(settings_path):
    """Construct explicit operation controls. No actions run when this is displayed."""
    return _notebook_controls(settings_path=settings_path)


def archive_notebook_controls(run_path="", *, original_mesh=None):
    """Construct the saved-only browser for a downloaded run."""
    return _notebook_controls(archive=True, run_path=run_path, original_mesh=original_mesh)


def _notebook_controls(*, settings_path=None, archive=False, run_path="", original_mesh=None):
    from IPython.display import HTML, clear_output, display
    import ipywidgets as widgets

    if archive:
        from plane_cut_bayesian_optimization_archive import open_archive
    else:
        from plane_cut_bayesian_optimization import browse_run, launch_run, preview

    def field(description, **kwargs):
        return widgets.Text(description=description, layout={"width": "100%"}, **kwargs)

    run_dir = field("BO run", value=str(run_path), placeholder=(
        "ダウンロードした bo_… フォルダの絶対パス" if archive else "再開・閲覧するBO runの絶対パス"
    ))
    if archive:
        mesh_path = field("元のメッシュ", value=str(original_mesh) if original_mesh is not None else "",
                          placeholder="任意：Miyabiで使った .msh のMac上の絶対パス")
    else:
        config = field("設定JSON", value=str(settings_path))
    fit_width = {"width": "100%", "max_width": "100%", "min_width": "0"}
    run_output, plot_output, grid_output, view_output, svg_output, compare_output = (
        widgets.Output(layout=fit_width) for _ in range(6)
    )
    sort_trials = widgets.Dropdown(description="並べ替え", disabled=True, options=[
        ("試行番号順", "trial"), ("精度順（RMSが小さい順）", "accuracy"),
    ], layout={"width": "20em", "max_width": "100%"})
    trial_table = widgets.HTML(layout=fit_width)
    selector = widgets.Dropdown(description="試行・候補", options=[("未選択", None)])
    step = widgets.IntSlider(description="表示上限", min=0, max=0, value=0, continuous_update=False)
    fit_step = widgets.Dropdown(description="GPのfit", options=[("最新", None)])
    default_axes, default_slices = _prediction_options({})
    section = widgets.Dropdown(description="GP断面", options=default_axes)
    fixed = widgets.Dropdown(description="固定位置", options=default_slices, value=.5)
    grid_region = widgets.Dropdown(description="エリア", options=[("全エリア", None)])
    grid_slice = widgets.Dropdown(description="グリッド u", options=[("未選択", None)])
    grid_bo = widgets.Checkbox(description="BO実測点を重ねる", value=True, indent=False)
    grid_summary = widgets.HTML(layout=fit_width)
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
        parameters = settings.get("fixed_parameters") or {}
        all_fixed = len(parameters) == len(_AXIS)
        packages = (plan["runtime"] or {}).get("packages", {})
        show_table(
            [{"元MSH": settings["original_mesh"], "BO専用出力": settings["output_root"],
              "試行予算": settings["max_attempts"], "初期Sobol": settings["initial_sobol_attempts"],
              "バッチサイズ": settings.get("batch_size", 1),
              "候補の同時実行数": settings.get("parallel_candidates", 1),
              "候補あたりのスレッド数": settings.get("threads"),
              "固定パラメータ": _fixed_label(parameters) or "なし",
              "GP開始の最低観測数": settings["min_valid_observations"], "期待パーツ数": settings["target_part_count"],
              "BO Python": settings["runtime_python"], "評価Python": settings["evaluation_python"]}],
            "実行条件",
        )
        show_table([{"BO設定": settings, "実効の計算・評価設定": plan["resolved"]}], "設定の詳細")
        if local_grid := settings.get("local_grid"):
            show_table([local_grid], "グリッド探索設定")
        if mh := settings.get("mh"):
            show_table([mh], "MH探索設定")
        required = ("numpy",) if all_fixed else ("botorch", "torch", "gpytorch", "numpy")
        if settings.get("mh") is not None:
            required += ("emcee",)
        print("BO依存", {name: packages.get(name) for name in required})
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

    def stop():
        active = state["active_worker"]
        if active is None or active["process"].poll() is not None:
            raise RuntimeError("このNotebookから起動した実行中のBOプロセスはありません。")
        if not (Path(active["run_dir"]) / "RUN_COMMITTED").is_file():
            raise RuntimeError("再開用の試行台帳を準備中です。準備が済んだら Stop を押してください。")
        if not active.get("stop_requested"):
            active["process"].send_signal(signal.SIGINT)
            active["stop_requested"] = True
        print("停止を要求しました。停止処理が終わったら、同じrunを Resume で再開できます。")

    def update_fits(_=None):
        saved = state["browse"]
        if saved is not None:
            selected = fit_step.value
            fits = prediction_choices(saved, through_step=step.value)
            final_label = "MH候補選定時" if saved.get("mh") else "グリッド範囲選定時"
            fit_step.options = [("最新", None), *[(final_label if number == _FINAL_BO_FIT else str(number),
                                                    number) for number, _ in fits]]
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

    def update_grid_slices(_=None):
        saved = state["browse"]
        counts = _grid_slices(trial_rows(saved), grid_region.value) if saved is not None else {}
        selected = grid_slice.value
        grid_slice.options = ([(f"{value:.8g}（{count} 点）", value) for value, count in sorted(counts.items())]
                              or [("未選択", None)])
        if counts:
            grid_slice.value = selected if selected in counts else max(sorted(counts), key=counts.get)
        grid_plot.disabled = not counts

    def show_grid_summary(saved, rows):
        grid = saved.get("grid")
        mh = saved.get("mh")
        grid_controls.layout.display = "" if grid is not None else "none"
        grid_plot.layout.display = "" if grid is not None else "none"
        if mh is not None:
            grid_panel.layout.display = ""
            winner = next((row for row in rows if row["trial_number"] == mh["best_trial_number"]), None)
            best_button.disabled = winner is None
            summary = {"状態": mh["status"], "出発点の試行番号": mh["start_trial_numbers"],
                       "計画したMH候補": mh["planned"], "確定済みMH候補": mh["completed"],
                       "MH提案数": mh["proposed_transitions"], "MH採択数": mh["accepted_transitions"],
                       "BOの最良試行": mh["bo_best_trial_number"], "MHの最良試行": mh["mh_best_trial_number"]}
            if winner is not None:
                summary.update({"最良試行": winner["trial_number"], "最良の実測RMS": winner["normalized_rms"]})
            grid_summary.value = _table_html([summary], "MH探索・最良平面")
            return
        grid_panel.layout.display = "" if grid is not None else "none"
        if grid is None:
            grid_summary.value = ""
            best_button.disabled = True
            return
        prediction = grid.get("prediction") or {}
        threshold = prediction.get("threshold_rms")
        winner = next((row for row in rows if row["trial_number"] == grid.get("best_trial_number")
                       and row["observed"]), None)
        best_button.disabled = winner is None
        region_rows = [{"エリア": r.get("region_id"), "予算": r.get("budget"), "各軸の点数": r.get("axis_counts"),
                        "実測中心の試行番号": r.get("measured_centers"), "外接範囲": r.get("bounds")}
                       for r in (grid.get("regions") or [])]
        summary = {"状態": grid.get("status"), "予測RMSの最小値": prediction.get("min_rms"),
                   "予測RMSの95パーセンタイル": prediction.get("percentile_95_rms"),
                   "予測RMSの閾値": threshold, "選定セル数": prediction.get("selected_cells"),
                   "計画したグリッド点": grid.get("planned"), "確定済みグリッド点": grid.get("completed"),
                   "BOの最良試行": grid.get("bo_best_trial_number"),
                   "グリッドの最良試行": grid.get("grid_best_trial_number")}
        if winner is not None:
            label = "採用平面" if (saved.get("checkpoint") or {}).get("status") == "finished" else "現時点の最良平面"
            summary.update({label: winner["trial_number"], "最良の実測RMS": winner["normalized_rms"],
                            "最良平面のパラメータ": {k: winner[k] for k in _AXIS}})
        grid_summary.value = _table_html([summary], "グリッド探索・最良平面") + _table_html(region_rows, "エリアの計画")
        selected = grid_region.value
        ids = [row["エリア"] for row in region_rows if type(row["エリア"]) is int]
        grid_region.options = [("全エリア", None), *[(f"エリア {region_id}", region_id) for region_id in ids]]
        grid_region.value = selected if selected in ids else None
        update_grid_slices()

    def browse():
        for output in (plot_output, grid_output, view_output, svg_output, compare_output):
            output.clear_output()
        state["browse"] = None
        grid_panel.layout.display = "none"
        selector.options = [("未選択", None)]
        trial_table.value = ""
        sort_trials.disabled = True
        if archive:
            selected_mesh = mesh_path.value.strip() or None
            saved = open_archive(run_dir.value.strip(), original_mesh=selected_mesh)
            state["archive_mesh"] = selected_mesh
        else:
            saved = browse_run(run_dir.value.strip())
        state["browse"] = saved
        rows = trial_rows(saved)
        step.max = max((row["trial_number"] for row in rows if row["committed"]), default=0)
        step.value = step.max
        settings = _saved_settings(saved)
        options, positions = _prediction_options(settings)
        current_axis = section.value
        section.options = options
        if current_axis in [value for _, value in options]:
            section.value = current_axis
        section.description = "GP曲線" if len(section.value) == 1 else "GP断面"
        section.disabled = len(options) == 1
        fixed.options = positions
        fixed.disabled = bool(settings.get("fixed_parameters"))
        fixed.description = "固定値" if fixed.disabled else "固定位置"
        if not fixed.disabled:
            fixed.value = min((value for _, value in positions), key=lambda value: abs(value - .5))
        fit_step.disabled = not section.value
        update_fits()
        show_table([saved["checkpoint"]], "チェックポイント")
        if settings.get("batch_size", 1) > 1:
            print("state の queued は待機中、running は実行中、finished は結果確定済みです。"
                  " Browse results を押すと状態を読み直します。")
        if saved["manifest"].get("training_policy") == "worst_observed_rms" and not fit_step.disabled:
            print("normalized_rms は観測RMSです。gp_training_rms は現在の確定試行から作る次回学習用RMSです。"
                  " gp_training_imputed が「はい」の行には、現在の最大観測RMSを表示します。")
        sort_trials.disabled = not rows
        update_trial_table()
        show_grid_summary(saved, rows)

    def show_page(operation, title, **options):
        saved = state["browse"]
        if saved is None:
            raise ValueError("Browse results でBO runを選択してください。")
        if archive:
            value = isolated_archive_display(saved["run_dir"], operation,
                                             original_mesh=state["archive_mesh"], **options)
        else:
            value = isolated_display(saved["run_dir"], operation, **options)
        if "page" in value:
            display(HTML(iframe_html(value["page"], title=title, height=value["height"])))
        return value

    def show_plots():
        show_page("plots", "BO履歴・パラメータ・GP断面", through_step=step.value,
                  fit_trial=fit_step.value, axes=section.value, fixed_normalized=fixed.value)

    def show_grid():
        show_page("grid", "グリッドの実測RMS", region_id=grid_region.value, u=grid_slice.value, show_bo=grid_bo.value)

    def chosen():
        if selector.value is None:
            raise ValueError("対象の試行・候補を明示的に選択してください。")
        return selector.value

    def show_candidate():
        show_page("candidate", "選択候補の保存形状", trial_number=chosen(), coordinates=coordinates.value,
                  surface_mode=surface.value, show_original=original.value, show_part_targets=target.value)

    def show_best():
        saved = state["browse"] or {}
        number = (saved.get("grid") or saved.get("mh") or {}).get("best_trial_number")
        if number is None:
            raise ValueError("採点を確定した最良平面がありません。")
        selector.value = number
        show_candidate()

    def export():
        result = show_page("export", "SVG ZIP", trial_number=chosen())
        if result["path"]:
            print("SVG ZIP", result["path"])
        else:
            show_table(result["fabrication_reasons"], "製作用SVGを出力できない理由")

    def show_svg_status():
        saved = state["browse"]
        if saved is None:
            raise ValueError("Browse results でBO runを選択してください。")
        trial, _, row = _selection(saved, chosen())
        show_table([{"試行": trial["proposal"]["trial_number"], "候補ID": row["candidate_id"],
                     "Miyabiでの完備判定": row.get("fabrication_complete")}], "選択候補の製作用SVG")
        if row.get("fabrication_reasons"):
            show_table(row["fabrication_reasons"], "保存された製作の診断")
        diagnostics = trial.get("artifact_diagnostics")
        if diagnostics:
            print("コピーしたファイルの診断")
            for item in diagnostics:
                print(item)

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
    grid_region.observe(update_grid_slices, names="value")
    browse_button = button("Browse results", run_output, browse)
    if archive:
        header = [run_dir, mesh_path, browse_button]
    else:
        header = [config, run_dir, widgets.HBox([
            button("Setup / Preview", run_output, show_preview),
            button("Run", run_output, lambda: start(resume=False), style="primary"),
            button("Resume", run_output, lambda: start(resume=True)),
            browse_button,
            button("Stop", run_output, stop, style="warning"),
        ], layout={"flex_flow": "row wrap"})]
    candidate_actions = [button("選択候補の3Dを表示", view_output, show_candidate),
                         button("Export selected", svg_output, export)]
    if archive:
        candidate_actions.insert(1, button("製作用SVGの状態", svg_output, show_svg_status))
    best_button = button("最良平面の3Dを表示", view_output, show_best)
    best_button.disabled = True
    grid_plot = button("グリッド断面を表示", grid_output, show_grid)
    grid_plot.disabled = True
    grid_controls = widgets.HBox([grid_region, grid_slice, grid_bo], layout={"flex_flow": "row wrap"})
    grid_panel = widgets.VBox([
        grid_summary,
        grid_controls,
        widgets.HBox([grid_plot, best_button], layout={"flex_flow": "row wrap"}),
        grid_output,
    ], layout={**fit_width, "display": "none"})
    return widgets.VBox([
        *header,
        run_output, sort_trials, trial_table,
        widgets.HBox([step, fit_step, section, fixed], layout={"flex_flow": "row wrap"}),
        button("履歴・断面を表示", plot_output, show_plots), plot_output, grid_panel,
        widgets.HBox([selector, coordinates, surface], layout={"flex_flow": "row wrap"}),
        widgets.HBox([original, target]),
        widgets.HBox(candidate_actions), view_output, svg_output,
        compare_ledger, grid_experiment, grid_report, compare_budget,
        button("保存済み結果を比較", compare_output, show_comparison), compare_output,
    ], layout=fit_width)

def _main():
    operations = {"plots": plots_page, "candidate": candidate_page, "export": export_selected,
                  "comparison": comparison_page, "grid": grid_results_page}
    archive = sys.argv[1] == "--archive"
    operation, run_dir, raw_options = sys.argv[2 if archive else 1:]
    try:
        options = json.loads(raw_options)
        if archive:
            from plane_cut_bayesian_optimization_archive import open_archive

            saved = open_archive(run_dir, original_mesh=options["original_mesh"])
            options = options["options"]
            if operation == "export":
                run = Path(saved["run_dir"])
                options["output_root"] = run.with_name(f"{run.name}_exports")
            elif operation == "comparison":
                options["allow_grid_relocation"] = True
        else:
            from plane_cut_bayesian_optimization import browse_run

            saved = browse_run(run_dir)
        value = operations[operation](saved, **options)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
        print(json.dumps({"ok": False, "message": str(error)}, ensure_ascii=False))
    else:
        print(json.dumps({"ok": True, "value": value}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    _main()
