"""Japanese 3D views for grid results."""

from base64 import b64encode
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from inverse_design_batch_visualization_viewer import (
    IntegratedSavedViewer, SURFACE_LABELS, _color, _escape, _number,
)
from plane_cut_grid_search_notebook_display import collapsible_table_html


_COORDINATES = {"design": "設計座標", "input": "入力メッシュの座標"}
_UNITS = {"design_unit": "設計単位", "unspecified": "未指定"}
_TARGETS = {"S_input": "入力パーツの目標面（S_input）", "S_design": "設計時の目標面（S_design）"}
_METRIC_SOURCES = {
    "committed comparison report": "保存済みの比較レポート",
    "unavailable": "利用できません",
}
_BOUNDARIES = {
    "boundaries.getBoundaryVars: sheet 0, all mesh boundary vertices, xyz":
        "膜0の全境界頂点をxyz方向に固定（boundaries.getBoundaryVars）",
    "boundaries.getBoundaryVars: sheet 0, all mesh boundary vertices, xyz; fused boundary shares variables with sheet 1":
        "膜0の全境界頂点をxyz方向に固定。接合境界の変数を膜1と共有（boundaries.getBoundaryVars）",
}
_REASON_PREFIXES = {
    "No readable surface has a verified common transform: ": "座標変換を確認できる保存形状がありません。 ",
    "No usable saved surface in this coordinate system; see input and transform diagnostics":
        "この座標系で表示できる保存形状がありません。入力と座標変換の診断を確認してください。",
    "Missing adopted source directory in the committed report": "保存済みレポートに採用元フォルダの記録がありません",
    "Adopted source directory moved or resolves elsewhere: ": "採用元フォルダが移動したか別の場所を参照しています。 ",
    "Adopted source path or key does not match the Design artifact":
        "採用元のパスまたは照合キーが逆設計結果と一致しません",
    "Invalid adopted Design artifact: ": "採用した逆設計結果を検証できません。 ",
    "Design artifact candidate, part or attempt ID differs from the report":
        "逆設計結果の候補ID、パーツID、または試行IDがレポートと一致しません",
    "Adopted Design artifact directory is missing": "採用した逆設計結果のフォルダがありません",
    "Saved input info part ID differs from the report": "保存された入力のパーツIDがレポートと一致しません",
    "Saved part transform, units or normalization source differ from the report":
        "保存されたパーツの座標変換、単位、または正規化元がレポートと一致しません",
    "design_target.npz unavailable; corresponding target cannot be evaluated":
        "design_target.npz がないため、設計時の目標面は評価できません",
    "input_target.npz unavailable; corresponding target cannot be evaluated":
        "input_target.npz がないため、対応する入力目標面は評価できません",
    "Unsplit original target unavailable; provide original_mesh or path_replacements. Parts remain displayed; overlay not verified.":
        "未分割の元目標面を確認できません。パーツの形状を表示しています。",
    "File missing or changed: ": "ファイルが見つからないか、内容が変わっています。 ",
    "No module named ": "モジュールが見つかりません。 ",
}
_DIAGNOSTIC_LABELS = {
    "invalid_saved_reference": "保存形状の読込",
    "invalid_saved_target_reference": "対応目標面の読込",
    "invalid_final_surface": "最終形状の読込",
    "invalid_common_transform": "座標変換の検証",
    "inconsistent_common_transform": "座標変換の一致確認",
    "unreadable_original_target": "未分割目標面の読込",
    "original_target_hash_mismatch": "未分割目標面が保存時と一致しません",
    "invalid_original_target": "未分割目標面の検証",
    "invalid_original_path": "未分割目標面のパス確認",
    "invalid_membrane_arrays": "上下膜の検証",
}

_COLUMNS = (
    "パーツID", "評価面", "目標面", "距離単位", "RMS →", "p95 →", "標本最大 →", "RMS ←",
    "評価値の出典", "面積サンプル", "最終吸引重み", "固定境界条件", "処理状態", "収束", "製作",
    "最終段階", "読込診断",
)


def localize_viewer_reason(message):
    """Translate known viewer messages, keeping paths and technical details."""
    from plane_cut_grid_search_report_display import localize_reason

    text = str(message)
    for prefix, label in _REASON_PREFIXES.items():
        if text.startswith(prefix):
            if prefix == "No readable surface has a verified common transform: ":
                detail = text[len(prefix):]
                detail = "。 ".join(localize_viewer_reason(item) for item in detail.split("; "))
                return label + detail
            return label + text[len(prefix):]
    part_id, separator, detail = text.partition(": ")
    if separator and part_id and not any(char.isspace() for char in part_id):
        localized = localize_viewer_reason(detail)
        if localized != detail:
            return f"{part_id} {localized}"
    return localize_reason(text)


def _diagnostic_text(diagnostic):
    if not isinstance(diagnostic, dict):
        return localize_viewer_reason(diagnostic)
    original = diagnostic.get("message", "")
    message = localize_viewer_reason(original)
    label = _DIAGNOSTIC_LABELS.get(diagnostic.get("code"))
    return f"{label}（{message}）" if label and message == original else message


def _status(value):
    from plane_cut_grid_search_report_display import localize_status

    if isinstance(value, dict):
        value = value.get("status")
    return {"confirmed": "確認済み", "unavailable": "利用できません"}.get(value) or localize_status(value or "unknown")


def _part_values(part, scene):
    from plane_cut_grid_search_report_display import localize_status

    record = part.get("record") or {}
    metrics = part.get("metrics") or {}
    forward, reverse = metrics.get("forward") or {}, metrics.get("reverse") or {}
    context = metrics.get("evaluation_context") or {}
    target = part.get("target_kind") or scene.get("target_kind", "S_input")
    unit = scene.get("unit", "unspecified")
    boundary = record.get("boundary_conditions", context.get("boundary_conditions", "unknown"))
    boundary_label = _BOUNDARIES.get(boundary, localize_status(boundary or "unknown"))
    metric_source = part.get("metrics_source") or "unavailable"
    reasons = [localize_viewer_reason(part["reason"])] if part.get("reason") else []
    reasons.extend(_diagnostic_text(item) for item in part.get("diagnostics", ()))
    sample_count, seed = (metrics.get(key) for key in ("sample_count", "seed"))
    sampling = f"サンプル数 {sample_count if sample_count is not None else '未確認'}、乱数シード {seed if seed is not None else '未確認'}"
    return (
        part["part_id"], "中心面", _TARGETS.get(target, target), _UNITS.get(unit, unit),
        _number(forward.get("rms")), _number(forward.get("p95")), _number(forward.get("sample_max")),
        _number(reverse.get("rms")), _METRIC_SOURCES.get(metric_source, metric_source), sampling,
        _number(record.get("final_fitting_weight", context.get("fitting_weight"))), boundary_label,
        _status(record.get("status")), _status(record.get("convergence")), _status(record.get("fabrication")),
        _status(part.get("final_stage")), "。 ".join(dict.fromkeys(filter(None, reasons))),
    )


def _metrics_html(scene):
    headers = "".join(f"<th style='padding:4px'>{_escape(column)}</th>" for column in _COLUMNS)
    rows = []
    for part in scene["parts"]:
        values = _part_values(part, scene)
        cells = "".join(f"<td style='padding:4px;border-bottom:1px solid #ddd'>{_escape(value)}</td>"
                        for value in values)
        rows.append(f"<tr>{cells}</tr>")
    aggregate = scene.get("aggregate") or {}
    groups = aggregate.get("groups") or []
    coverage = groups[0].get("target_area_coverage") if len(groups) == 1 else None
    coverage_label = _number(coverage * 100) + " %" if coverage is not None else "未確認"
    missing = _escape(", ".join(map(str, aggregate.get("missing_part_ids", []))) or "なし")
    summary = (f"評価できたパーツの集計。RMS → {_number(aggregate.get('forward_rms'))}、"
               f"RMS ← {_number(aggregate.get('reverse_rms'))}。評価範囲の面積比 {coverage_label}。"
               f"未評価パーツID {missing}。")
    return ("<div style='overflow:auto'><table style='border-collapse:collapse;font-size:12px;text-align:left'>"
            f"<thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>{summary}</p>")


class _JapaneseGridViewer(IntegratedSavedViewer):
    def _update_annotations(self):
        coordinates = self.scene.get("coordinates", "design")
        unit = self.scene.get("unit", "unspecified")
        mode = SURFACE_LABELS[self.surface_mode]
        parts = [
            f"表示面 {_escape(mode)}。座標 {_escape(_COORDINATES.get(coordinates, coordinates))}。"
            f"距離単位 {_escape(_UNITS.get(unit, unit))}。",
        ]
        if self._unavailable_modes:
            parts.append("保存された上下膜の座標が利用できないため、中心面を表示します。")
        if self._mode_notice:
            parts.append(_escape(self._mode_notice))
        if self.surface_mode != "mid_surface":
            parts.append("上側・下側は保存データ中の膜番号0・1に対応します。表には中心面の評価値を表示します。")
        if self.target_view is None:
            parts.append("<b>元の未分割目標面は利用できません。</b>")
        for (part_id, mode), reason in self._render_errors.items():
            message = f"{part_id} の {SURFACE_LABELS[mode]} を表示できません。 {localize_viewer_reason(reason)}"
            parts.append(_escape(message))
        parts.extend(_escape(_diagnostic_text(item)) for item in self.scene.get("diagnostics", ()))
        self.message.value = " ".join(parts)
        self.legend.value = "　".join(f"<span style='color:{color}'>■</span> {_escape(part_id)}"
                                     for part_id, color in self.colors.items())
        self.table.value = collapsible_table_html(_metrics_html(self.scene), "パーツごとの評価表を開く / 閉じる")
        self._record_state()


def build_candidate_viewer(scene):
    """Build the shared geometry viewer with Japanese grid annotations."""
    # The renderer has a one-time optional dependency message on import.
    with redirect_stdout(StringIO()) as output:
        import tri_mesh_viewer  # noqa: F401  (the base viewer imports and uses this module)
    for line in output.getvalue().splitlines():
        prefix = "Failed to load offscreen viewer: "
        if line.startswith(prefix):
            detail = localize_viewer_reason(line[len(prefix):])
            print(f"オフスクリーン表示機能を読み込めませんでした。{detail}")
        else:
            print(line)
    return _JapaneseGridViewer(scene, part_target_overlay=True, allow_error_color=False)


def _candidate_preview_png(meshes, limits):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    background = "#fafafa"
    figure = Figure(figsize=(3.4, 2.9), dpi=110, facecolor=background)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0, 0, 1, 1), projection="3d", facecolor=background)
    axis.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
    axis.set_box_aspect((1, 1, 1), zoom=1.15)
    axis.set_proj_type("ortho")
    axis.view_init(elev=24, azim=-55)
    axis.set_axis_off()

    light = np.array([.25, -.7, .67])
    light /= np.linalg.norm(light)
    polygons, face_colors = [], []
    for vertices, faces, color, opacity in meshes:
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        incidence = np.sum(normals * light, axis=1)
        luminance = .65 + .35 * np.divide(np.abs(incidence), lengths, out=np.zeros_like(incidence), where=lengths > 0)
        rgba = np.tile(to_rgba(color, opacity), (len(triangles), 1))
        rgba[:, :3] *= luminance[:, None]
        polygons.append(triangles)
        face_colors.append(rgba)
    # Sort all surfaces together, including the translucent target, by face depth.
    axis.add_collection3d(Poly3DCollection(np.concatenate(polygons), facecolors=np.concatenate(face_colors),
                                          edgecolors="none", antialiased=False))
    with BytesIO() as buffer:
        canvas.print_png(buffer)
        return buffer.getvalue()


_GALLERY_COLUMNS = "repeat(auto-fill,minmax(min(100%,255px),1fr))"
_GALLERY_FRAME = (374, 319)
_GALLERY_EMPTY = "<p>暫定順位に入った候補はありません。</p>"


def _gallery_caption(row):
    return f"{row['observed_rank']}位 · <code>{_escape(row['candidate_id'])}</code>"


def _gallery_notices(notices):
    return "".join(f'<div style="font-size:.85em;overflow-wrap:anywhere">{_escape(note)}</div>' for note in notices)


def _gallery_legend():
    colors = [(side, _color(side)) for side in ("positive", "negative")]
    colors.append(("未分割の目標形状", "#999999"))
    return "　".join(f'<span style="color:{color}">■</span> {label}' for label, color in colors)


def _gallery_card(row, picture, notices):
    return (f'<figure style="margin:0;padding:8px;border:1px solid #aaa;border-radius:6px">'
            f'<figcaption style="overflow-wrap:anywhere">{_gallery_caption(row)}</figcaption>'
            f'{picture}{_gallery_notices(notices)}</figure>')


def _gallery_sections(groups, comparison_group, picture):
    sections = [f"<p>{_gallery_legend()}</p>"]
    for group_id, entries in groups.items():
        if len(groups) > 1 or comparison_group is not None:
            sections.append(f'<p style="overflow-wrap:anywhere">比較グループ <code>{_escape(group_id)}</code></p>')
        gallery = "".join(_gallery_card(row, picture(row, meshes) if meshes else "", notices)
                          for row, meshes, notices in entries)
        sections.append(f'<div style="display:grid;grid-template-columns:{_GALLERY_COLUMNS};'
                        f'gap:10px;margin-bottom:16px">{gallery}</div>')
    return "".join(sections)


def _observed_gallery_data(report, comparison_group):
    from plane_cut_grid_search_visualization import build_candidate_scene, ranking_rows

    groups = defaultdict(list)
    lows, highs = [], []
    for row in ranking_rows(report, comparison_group=comparison_group):
        if row["observed_rank"] is None:
            continue
        meshes, notices = [], []
        try:
            scene = build_candidate_scene(report, row["candidate_id"])
        except (OSError, ValueError) as error:
            notices.append(f"候補を表示できませんでした。{localize_viewer_reason(error)}")
        else:
            for part in scene["parts"]:
                part_id = part["part_id"]
                if not part.get("valid"):
                    reason = localize_viewer_reason(part.get("reason") or "保存形状がありません。")
                    notices.append(f"{part_id} を表示できません。{reason}")
                    continue
                side = part_id.partition("__component_")[0]
                color = _color(side) if side in ("positive", "negative") else part.get("color", _color(part_id))
                meshes.append((part["vertices"], part["faces"], color, 1.0))
            target = scene.get("original_target")
            if target is None:
                notices.append("未分割の目標形状を表示できません。")
            else:
                meshes.append((target["vertices"], target["faces"], "#999999", .2))
            for vertices, _, _, _ in meshes:
                lows.append(vertices.min(axis=0))
                highs.append(vertices.max(axis=0))
        groups[row["comparison_group"]].append((row, meshes, notices))
    limits = None
    if lows:
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        center = (low + high) / 2
        radius = (high - low).max() * .55
        limits = tuple(zip(center - radius, center + radius))
    return groups, limits


def _threejs_source():
    # Use the bundle built by the repository's existing pythreejs setup.
    spec = find_spec("pythreejs")
    locations = spec.submodule_search_locations if spec else ()
    for package in locations or ():
        for path in (Path(package) / "static/three.js", Path(package) / "pythreejs/static/three.js"):
            if path.is_file():
                return path.read_text(encoding="utf-8")
    return None


def _static_gallery(groups, limits, comparison_group):
    def picture(row, meshes):
        png = b64encode(_candidate_preview_png(meshes, limits)).decode("ascii")
        return (f'<img src="data:image/png;base64,{png}" alt="{_escape(row["candidate_id"])} の統合パーツ" '
                'style="display:block;width:100%;height:auto" />')

    return _gallery_sections(groups, comparison_group, picture)


def _interactive_gallery(groups, limits, comparison_group, three):
    center = np.mean(limits, axis=1)
    radius = (limits[0][1] - limits[0][0]) / 2
    geometry_ids, geometries, views = {}, [], []
    width, height = _GALLERY_FRAME

    def picture(row, meshes):
        view = []
        for vertices, faces, color, opacity in meshes:
            positions = ((vertices - center) / radius).astype("<f4").tobytes()
            indices = faces.astype("<u4").tobytes()
            key = (sha256(positions).digest(), sha256(indices).digest())
            if key not in geometry_ids:
                geometry_ids[key] = len(geometries)
                geometries.append({"positions": b64encode(positions).decode("ascii"),
                                   "indices": b64encode(indices).decode("ascii")})
            view.append((geometry_ids[key], color, opacity))
        views.append(view)
        return (f'<canvas width="{width}" height="{height}" aria-label="{_escape(row["candidate_id"])} の統合パーツ" '
                f'style="display:block;width:100%;aspect-ratio:{width}/{height};'
                'background:#fafafa;cursor:grab;touch-action:none"></canvas>')

    body = _gallery_sections(groups, comparison_group, picture)
    gallery_id = "inflatables-gallery-" + uuid4().hex
    payload = json.dumps([geometries, views], separators=(",", ":")).replace("<", "\\u003c")
    script = Path(__file__).with_name("plane_cut_grid_gallery.js").read_text(encoding="utf-8")
    # Isolate the UMD bundle from Jupyter's AMD loader and other outputs.
    return (f'<div id="{gallery_id}"><p>各プレビューをドラッグして回転できます。</p>'
            '<p data-webgl-error hidden>ブラウザで対話型3D表示を開始できませんでした。</p>'
            f'{body}<script type="application/json">{payload}</script></div>'
            '<script>(() => {const bundle = {exports: {}};'
            f'(function(module, exports, define) {{\n{three}\n}})(bundle, bundle.exports, undefined);\n'
            f'{script}\n'
            f'const gallery = document.getElementById("{gallery_id}");'
            'mountCandidateGallery(bundle.exports, gallery, ...JSON.parse(gallery.querySelector("script").textContent));'
            '})();</script>')


def observed_candidate_gallery_html(report, *, comparison_group=None):
    """Render saved ranked candidates as independently rotatable views."""
    groups, limits = _observed_gallery_data(report, comparison_group)
    if not groups:
        return _GALLERY_EMPTY
    if limits is None:
        return _gallery_sections(groups, comparison_group, None)
    three = _threejs_source()
    if three is None:
        return ("<p>対話型3D表示を読み込めませんでした。静止画を表示します。</p>"
                + _static_gallery(groups, limits, comparison_group))
    return _interactive_gallery(groups, limits, comparison_group, three)


def display_observed_candidate_gallery(report, *, comparison_group=None):
    """Display the observed candidate gallery in a notebook cell."""
    from IPython.display import HTML, display

    display(HTML(observed_candidate_gallery_html(report, comparison_group=comparison_group)))
