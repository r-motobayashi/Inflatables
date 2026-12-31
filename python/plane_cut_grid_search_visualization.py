"""Inspect a committed plane grid report and display one adopted candidate."""
from __future__ import annotations

from collections import defaultdict
from html import escape
import math
from pathlib import Path

from inverse_design_batch_visualization import prepare_scene_data
from inverse_design_batch_visualization_data import load_saved_references


_STYLES = {
    "ranked": ("RMS 有効", "circle", "#374151"),
    "not_converged": ("逆設計未収束", "diamond", "#b45309"),
    "unknown_convergence": ("収束未確認", "diamond-open", "#a16207"),
    "flattening_failed": ("平面展開の失敗記録あり", "square-open", "#1d4ed8"),
    "timeout": ("タイムアウト", "x", "#1d4ed8"),
    "process_failed": ("異常終了", "cross", "#1d4ed8"),
    "rejected": ("切断・事前検査棄却", "square", "#1d4ed8"),
    "interrupted": ("中断", "circle-open", "#a16207"),
    "not_run": ("未実行", "circle-open", "#64748b"),
    "metric_missing": ("指標欠損・評価対象外", "x", "#64748b"),
    "other_group": ("比較グループ外", "square-open", "#94a3b8"),
    "alias": ("同じ平面の格子点", "diamond-open", "#475569"),
}

_PLOTLY_CONFIG_JA = {
    "locale": "ja",
    "locales": {"ja": {"dictionary": {
        "Download plot as a PNG": "グラフをPNGで保存",
        "Download plot": "グラフを保存",
        "Preparing image - this may take a few seconds": "画像を準備しています",
        "Image download succeeded": "画像を保存しました",
        "Sorry, there was a problem downloading your image!": "画像を保存できませんでした",
        "Zoom": "拡大・縮小",
        "Pan": "移動",
        "Box Select": "範囲を選択",
        "Lasso Select": "自由な形で範囲を選択",
        "Zoom in": "拡大",
        "Zoom out": "縮小",
        "Autoscale": "軸の範囲を自動調整",
        "Reset axes": "軸の範囲をリセット",
        "Orbital rotation": "自由に回転",
        "Turntable rotation": "縦軸を基準に回転",
        "Reset camera to default": "カメラを初期位置に戻す",
        "Reset camera to last save": "カメラを前回の保存位置に戻す",
        "Toggle Spike Lines": "補助線を切り替え",
        "Show closest data on hover": "最も近い点の情報を表示",
        "Compare data on hover": "同じ軸位置の情報を比較",
        "Double-click on legend to isolate one trace": "凡例をダブルクリックすると、その項目だけが表示されます",
        "Double-click to zoom back out": "ダブルクリックで表示範囲を戻せます",
        "Produced with Plotly.js": "Plotly.jsで作成",
    }}},
}


def _rms(row):
    value = row.get("normalized_rms")
    if (row.get("observed_eligible") is True and isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value)):
        return value
    return None


def _as_status(value):
    return value.get("status") if isinstance(value, dict) else value


def _candidate_diagnostics(row):
    """Collect the saved execution and evaluation evidence without reading geometry."""
    reasons = list(row.get("reasons", []))
    stages = []
    repair = row.get("boundary_repair") or {}
    processes = [row.get("execution"), row.get("cut_details", {}).get("process"), repair.get("process")]
    if row.get("precheck") == "rejected":
        if repair.get("status") == "failed":
            stages.append("boundary_repair")
        else:
            stages.append("cut" if row.get("cut") not in ("valid", "baseline") else "precheck")
    for check in row.get("precheck_details", {}).get("reasons", []):
        reasons.append(": ".join(str(check[k]) for k in ("code", "message") if check.get(k)))
    for pid, failure in row.get("failures", {}).items():
        stages.append(failure.get("stage"))
        processes.append(failure.get("process"))
        reasons.extend(f"{pid}: {reason}" for reason in failure.get("inspection", {}).get("reasons", []))
        processes.append(failure.get("part_execution"))
        stages.append(failure.get("part_stage"))
        if failure.get("part_error"):
            reasons.append(f"{pid}: {failure['part_error']}")
    reload_status = {}
    fabrication_status = {}
    convergence_status = {}
    for part in row.get("parts", []):
        pid, record = part["part_id"], part.get("record") or {}
        quality = part.get("quality") or {}
        processes.append(record.get("execution"))
        if record.get("status") == "failed":
            stages.append(record.get("interrupted_stage") or record.get("stage"))
        if quality.get("last_regularized_success") is False:
            stages.append("regularized_parameterization")
        reasons.extend(f"{pid}: {reason}" for reason in part.get("reasons", []))
        exception = record.get("exception") or {}
        if exception.get("message"):
            reasons.append(f"{pid}: {exception['message']}")
        for item in quality.get("design_optimization", []):
            if isinstance(item, dict) and item.get("message") and quality.get("optimization_quality") != "converged":
                reasons.append(f"{pid}: {item['message']}")
        reload_status[pid] = (record.get("diagnostics") or {}).get("saved_state_verification", {}).get("status", "not_run")
        fabrication_status[pid] = _as_status(record.get("fabrication")) or "unknown"
        convergence_status[pid] = quality.get("optimization_quality", "unknown")
    for item in row.get("reference_diagnostics", []):
        reasons.append(f"{item['part_id']}: {item['code']} {item.get('path', '')}")
    logs = []
    for process in (p for p in processes if isinstance(p, dict)):
        for name in ("timed_out", "signal", "returncode"):
            if process.get(name):
                reasons.append(f"{name}={process[name]}")
        if process.get("log_path"):
            logs.append(process["log_path"])
    refs = row.get("part_references", [])
    logs.extend(log for ref in refs for log in ref.get("log_paths", []))
    runs = [ref["source_run"] for ref in refs if ref.get("source_run")]
    if row.get("source_run"):
        runs.append(row["source_run"])
    return {
        "reasons": list(dict.fromkeys(filter(None, reasons))),
        "failure_stages": list(dict.fromkeys(filter(None, stages))),
        "processes": [p for p in processes if isinstance(p, dict)],
        "log_paths": list(dict.fromkeys(logs)),
        "source_runs": list(dict.fromkeys(runs)),
        "optimizer_reload": reload_status, "fabrication_status": fabrication_status,
        "design_convergence": convergence_status,
    }


def _state(row, diagnostics):
    processes = diagnostics["processes"]
    quality = row.get("optimization_quality")
    if any(p.get("timed_out") or p.get("execution") == "timeout" for p in processes):
        return "timeout"
    if any(p.get("interrupted") or p.get("execution") == "interrupted" for p in processes) or row.get("scheduling") == "interrupted":
        return "interrupted"
    if any(p.get("signal") or p.get("returncode") or p.get("execution") in ("native_crash", "exception")
           for p in processes):
        return "process_failed"
    if row.get("precheck") == "rejected":
        return "rejected"
    if any("parameterization" in stage or "flatten" in stage for stage in diagnostics["failure_stages"]):
        return "flattening_failed"
    if quality == "nonconverged":
        return "not_converged"
    if _rms(row) is not None:
        return "ranked" if quality == "converged" else "unknown_convergence"
    if _as_status(row.get("execution")) in (None, "not_run", "running") and not row.get("part_references"):
        return "not_run"
    return "metric_missing"


def ranking_rows(report, *, comparison_group=None):
    """Ranked values plus diagnostics, reconstructed from the saved report."""
    rows = []
    for row in report["rows"]:
        if comparison_group is not None and row["comparison_group"] != comparison_group:
            continue
        value = _rms(row)
        details = _candidate_diagnostics(row)
        details["state"] = _state(row, details)
        details.pop("processes")
        rows.append({
            "comparison_group": row["comparison_group"], "candidate_id": row["candidate_id"],
            **row["display_grid"], "K": row.get("K"),
            "observed_rank": row.get("observed_rank") if value is not None else None,
            "verified_rank": row.get("verified_rank") if value is not None else None,
            "observed_eligible": row.get("observed_eligible"), "verified_eligible": row.get("verified_eligible"),
            "coverage_input": row.get("coverage_input"), "normalized_rms": value,
            "diagnostic_partial_normalized_rms": row.get("normalized_rms") if value is None else None,
            "diagnostic_partial_evaluated_ids": row.get("evaluated_ids") if value is None else None,
            "final_equilibrium": row.get("final_equilibrium"), "optimization_quality": row.get("optimization_quality"),
            "precheck": row.get("precheck"), "boundary_repair": row.get("boundary_repair"),
            "comparison_target_source": row.get("comparison_target_source"),
            "execution": _as_status(row.get("execution")),
            "fabrication_complete": row.get("fabrication_complete"), "fabrication_reasons": row.get("fabrication_reasons", []),
            "cut_length_design": row.get("cut_length_design"), "min_part_area_ratio": row.get("min_part_area_ratio"),
            "wall_seconds": row.get("wall_seconds"), "result_path": row.get("result_path"),
            **details,
        })
    return sorted(rows, key=lambda row: (row["comparison_group"], row["observed_rank"] is None,
                                        row["observed_rank"] or 0, row["candidate_id"]))


def offset_unit_ja(unit):
    return {"L_input": "入力の対角長の比", "unspecified": "単位未指定"}.get(unit, unit)


def offset_symbol(offset):
    return "u" if offset.get("mode") == "projection_fraction" else "d"


def _hover(row, point, state, *, color_value=None, representative=None, offset_key, unit_suffix):
    from plane_cut_grid_search_report_display import localize_reason, localize_status

    fields = [
        ("候補ID", row["candidate_id"]),
        ("設定値", f"φ={point['phi_deg']}°, ψ={point['psi_deg']}°, {offset_key}={point[offset_key]}{unit_suffix}"),
        ("状態", _STYLES[state][0]), ("比較グループ", row["comparison_group"]),
        ("正規化 RMS", color_value),
        ("暫定順位（Observed）", row["observed_rank"] if color_value is not None else None),
        ("検証済み順位（Verified）", row["verified_rank"] if color_value is not None else None),
    ]
    if representative is not None:
        fields.append(("代表点", f"φ={representative['phi_deg']}°, ψ={representative['psi_deg']}°, "
                                   f"{offset_key}={representative[offset_key]}{unit_suffix}"))
    if offset_key == "u":
        fields.append(("対応する d / L_input", point.get("d_over_L_input")))
    fields += [("評価範囲の面積比", row.get("coverage_input")),
               ("設計の収束", localize_status(row.get("optimization_quality"))),
               ("診断理由", " / ".join(localize_reason(reason) for reason in row["reasons"]) or "—")]
    return "<br>".join(f"{label} {escape(str(value)) if value is not None else '—'}"
                       for label, value in fields)


def _color_axis(values):
    if not values:
        return {"showscale": False}
    low, high = min(values), max(values)
    if low == high:
        margin = max(low * .01, 1e-15)
        low = max(0, low - margin)
        if math.isfinite(high + margin):
            high += margin
    return {
        "cmin": low,
        "cmax": high,
        "colorscale": "Jet",
        "colorbar": {"title": "正規化 RMS"},
    }


def _place_legend_below_plot(figure, height):
    entries = sum(trace.showlegend is not False for trace in figure.data)
    # A vertical list has one row per entry even when the notebook pane narrows.
    legend_height = 24 * entries + 16 if entries else 0
    figure.update_layout(
        height=height + legend_height,
        margin={"b": 80 + legend_height},
        legend={"orientation": "v", "x": .04, "xref": "container", "xanchor": "left",
                "y": 0, "yref": "container", "yanchor": "bottom"},
    )


def build_grid_figures(report, *, comparison_group, offset_index):
    """Build 3D parameters and a raw-index slice for exactly one comparison group."""
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise ImportError("グラフには Plotly が必要です。Notebook の Python 環境に plotly を追加してください。") from error

    grid = report["grid"]
    axes = grid["axes"]
    phi, psi, offset = axes["phi_deg"], axes["psi_deg"], axes["offset"]
    offsets = offset["values"]
    if type(offset_index) is not int or not 0 <= offset_index < len(offsets):
        raise ValueError(f"OFFSET_INDEX には保存されたオフセットの番号（0〜{len(offsets) - 1}の整数）を指定してください。")
    rows = {r["candidate_id"]: r for r in ranking_rows(report)}
    if comparison_group not in {r["comparison_group"] for r in rows.values()}:
        raise ValueError("COMPARISON_GROUP には保存済みレポートにある比較グループIDを指定してください。")
    color_values = {cid: row["normalized_rms"] for cid, row in rows.items()
                    if row["comparison_group"] == comparison_group and row["normalized_rms"] is not None}
    color_axis = _color_axis(list(color_values.values()))
    offset_key = offset_symbol(offset)
    unit_suffix = f" [{offset_unit_ja(offset['unit'])}]" if offset_key == "d" else ""
    metadata = {name: report.get(name) for name in ("experiment_id", "report_id", "comparison_sha256", "grid_sha256")}
    metadata.update(comparison_group=comparison_group, offset_index=offset_index, offset=offsets[offset_index],
                    offset_mode=offset["mode"])

    scatter = go.Figure()
    scatter_groups = defaultdict(list)
    for row in rows.values():
        selected_group = row["comparison_group"] == comparison_group
        state = row["state"] if selected_group else "other_group"
        scatter_groups[state, row["candidate_id"] in color_values].append(row)
    for (state, colored), members in scatter_groups.items():
        label, symbol, color = _STYLES[state]
        marker = {"symbol": symbol, "size": 5, "color": color}
        if colored:
            marker.update(color=[color_values[r["candidate_id"]] for r in members], coloraxis="coloraxis")
        scatter.add_trace(go.Scatter3d(
            x=[r["phi_deg"] for r in members], y=[r["psi_deg"] for r in members],
            z=[r[offset_key] for r in members],
            mode="markers", name=label, marker=marker,
            text=[_hover(r, r, state, color_value=color_values.get(r["candidate_id"]),
                         offset_key=offset_key, unit_suffix=unit_suffix) for r in members],
            hovertemplate="%{text}<extra></extra>",
        ))
    scatter.update_layout(title="切断面のパラメータ空間", meta=metadata, coloraxis=color_axis, scene={
        "xaxis_title": "方位角 φ（度）", "yaxis_title": "仰角 ψ（度）",
        "zaxis_title": f"オフセット {offset_key}{unit_suffix}",
    })
    _place_legend_below_plot(scatter, 520)

    z = [[None] * len(phi) for _ in psi]
    text = [[None] * len(phi) for _ in psi]
    overlays = defaultdict(list)
    for point in grid["grid_points"]:
        i, j, k = point["grid_index"]
        if k != offset_index:
            continue
        cid = point["candidate_id"]
        row = rows[cid]
        alias = point["grid_index"] != point["representative_grid_index"]
        state = ("alias" if alias else row["state"] if row["comparison_group"] == comparison_group else "other_group")
        value = None if alias else color_values.get(cid)
        description = _hover(row, point, state, color_value=value, representative=row if alias else None,
                             offset_key=offset_key, unit_suffix=unit_suffix)
        if value is not None:
            z[j][i], text[j][i] = value, description
        if value is None or state != "ranked":
            overlays[state].append((i, j, description))
    heatmap = go.Figure(go.Heatmap(
        x=list(range(len(phi))), y=list(range(len(psi))), z=z, text=text,
        coloraxis="coloraxis", zsmooth=False, connectgaps=False, hoverongaps=False,
        hovertemplate="%{text}<extra></extra>", name="正規化 RMS", showlegend=False,
    ))
    for state, items in overlays.items():
        label, symbol, color = _STYLES[state]
        heatmap.add_trace(go.Scatter(
            x=[i for i, _, _ in items], y=[j for _, j, _ in items], text=[t for _, _, t in items],
            mode="markers", name=label, marker={"symbol": symbol, "color": color, "size": 9},
            hovertemplate="%{text}<extra></extra>",
        ))
    offset_label = offset.get("decimal_values", offsets)[offset_index]
    heatmap.update_layout(
        title=f"オフセット断面（番号 {offset_index}、{offset_key} = {offset_label}{unit_suffix}）",
        meta=metadata, coloraxis=color_axis,
        xaxis={"title": "方位角 φ（度）", "tickmode": "array", "tickvals": list(range(len(phi))),
               "ticktext": axes.get("phi_deg_decimal_values", [str(x) for x in phi]),
               "range": [-.5, len(phi) - .5], "automargin": True},
        yaxis={"title": "仰角 ψ（度）", "tickmode": "array", "tickvals": list(range(len(psi))),
               "ticktext": axes.get("psi_deg_decimal_values", [str(x) for x in psi]),
               "range": [-.5, len(psi) - .5], "automargin": True},
    )
    _place_legend_below_plot(heatmap, 460)
    return {"scatter": scatter, "heatmap": heatmap}


def save_grid_figures(report, output_dir, *, comparison_group, offset_index):
    """Save Plotly JSON with the comparison identity and selected slice in each figure."""
    figures = build_grid_figures(report, comparison_group=comparison_group, offset_index=offset_index)
    output = Path(output_dir).expanduser().resolve()
    payloads = {name: figure.to_json() for name, figure in figures.items()}
    output.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, payload in payloads.items():
        path = output / f"{name}.plotly.json"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        paths[name] = path
    return paths


def grid_figures_html(figures):
    """Render interactive figures in one self-contained notebook frame."""
    first = figures["scatter"].to_html(full_html=False, include_plotlyjs=True,
                                       config=_PLOTLY_CONFIG_JA)
    second = figures["heatmap"].to_html(full_html=False, include_plotlyjs=False,
                                        config=_PLOTLY_CONFIG_JA)
    height = figures["scatter"].layout.height + figures["heatmap"].layout.height + 10
    page = f'<!doctype html><html lang="ja"><meta charset="utf-8"><body style="margin:0">{first}{second}</body></html>'
    return (f'<iframe title="切断面のグリッド分析" sandbox="allow-scripts" '
            f'style="width:100%;height:{height}px;border:0" srcdoc="{escape(page, quote=True)}"></iframe>')


def build_candidate_scene(report, candidate_id, *, surface_mode="mid_surface", coordinates="design"):
    """Read and validate adopted geometry for just one explicit candidate."""
    from plane_cut_grid_search_report_display import localize_reason

    row = next((r for r in report["rows"] if r["candidate_id"] == candidate_id), None)
    if row is None:
        raise ValueError(f"候補IDが保存済みレポートに見つかりません。候補ID {candidate_id}")
    if not row["expected_ids"]:
        reasons = [localize_reason(reason) for reason in _candidate_diagnostics(row)["reasons"]]
        raise ValueError(f"{candidate_id} の切断パーツに保存形状がありません。 " + " / ".join(reasons))
    manifest = report["input_manifest"]
    saved = load_saved_references(row, report_dir=report["report_dir"], input_manifest=manifest)
    scene = prepare_scene_data(saved, original_mesh_sha256=manifest["mesh_sha256"], surface_mode=surface_mode,
                               coordinates=coordinates, target_kind="S_input")
    scene["candidate_id"] = candidate_id
    scene["aggregate"] = row.get("aggregate")
    scene["aggregate_scope"] = "committed comparison report"
    return scene


class CandidateViewerSelection:
    """Own the integrated viewer for the current selection, initially empty."""

    def __init__(self, report):
        self.report = report
        self.viewer = None
        self.candidate_id = None

    def select(self, candidate_id):
        if candidate_id == self.candidate_id:
            return self.viewer
        self.close()
        if candidate_id:
            from plane_cut_grid_search_viewer_display import build_candidate_viewer

            scene = build_candidate_scene(self.report, candidate_id)
            self.viewer = build_candidate_viewer(scene)
            self.candidate_id = candidate_id
        return self.viewer

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
        self.viewer = None
        self.candidate_id = None
