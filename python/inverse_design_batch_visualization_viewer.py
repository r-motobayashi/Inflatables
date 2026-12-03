"""One shared pythreejs scene for saved inverse-design geometry.

The module imports only NumPy and Python's standard library until a viewer is
built. No optimizer, pickle, inflation, or equilibrium APIs are used. The
existing MeshFEM TriMeshViewer's superView API supplies the shared camera and
scene; all meshes receive one common rendering transform.
"""
from __future__ import annotations

import hashlib
import html
import math
import colorsys

import numpy as np


SURFACE_LABELS = {
    "mid_surface": "中心面", "both": "上下膜", "upper": "上側膜（sheet 0）", "lower": "下側膜（sheet 1）",
}


def _normals(vertices, faces):
    """Finite NumPy vertex normals, without renderer/native normal generation."""
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    normals = np.zeros_like(vertices)
    if len(faces):
        triangles = vertices[faces]
        first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        scale = np.maximum(np.abs(first).max(axis=1), np.abs(second).max(axis=1))
        normal = np.cross(np.divide(first, scale[:, None], out=np.zeros_like(first), where=scale[:, None] > 0),
                          np.divide(second, scale[:, None], out=np.zeros_like(second), where=scale[:, None] > 0))
        length = np.linalg.norm(normal, axis=1)
        normal = np.divide(normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0)
        for corner in range(3):
            np.add.at(normals, faces[:, corner], normal)
    length = np.linalg.norm(normals, axis=1)
    normals = np.divide(normals, length[:, None], out=np.zeros_like(normals), where=length[:, None] > 0)
    normals[length == 0] = [0, 0, 1]
    if not np.isfinite(normals).all():
        raise ValueError("Nonfinite rendering normals")
    return normals.astype(np.float32)


def _color(part_id):
    value = int(hashlib.sha256(str(part_id).encode()).hexdigest()[:12], 16)
    hue = (value % 1000003) / 1000003
    rgb = colorsys.hsv_to_rgb(hue, .68, .86)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _number(value):
    if isinstance(value, (float, int, np.number)) and math.isfinite(value):
        return f"{value:.6g}"
    return "—"


def _escape(value):
    return html.escape(str(value))


def _box_geometry(vertices):
    points = np.vstack(vertices)
    low, high = points.min(axis=0), points.max(axis=0)
    maximum = float(np.max(high - low))
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Scene has no finite positive spatial extent")
    # A nonzero dummy box gives the existing viewer a stable global bbox. It is
    # hidden after construction; no part's geometry is translated independently.
    span = high - low
    high = np.where(span > 0, high, low + maximum * 1e-6)
    vertices = np.array([[x, y, z] for z in [low[2], high[2]]
                         for y in [low[1], high[1]] for x in [low[0], high[0]]])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7],
                      [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int64)
    return vertices, faces


class IntegratedSavedViewer:
    """Stateful scene/UI controller; use ``widget`` to display and ``close`` on replacement."""

    def __init__(self, scene, *, surface_mode="mid_surface", color_mode="part", target_opacity=.2,
                 show_target=True, part_target_overlay=False, allow_error_color=True,
                 vmin=0., vmax=None, width=950, height=650):
        if surface_mode == "membranes":
            surface_mode = "both"
        if surface_mode not in SURFACE_LABELS:
            raise ValueError(f"Unknown surface_mode: {surface_mode}")
        if color_mode not in ("part", "error"):
            raise ValueError("color_mode must be part or error")
        if surface_mode != "mid_surface" and color_mode == "error":
            raise ValueError("誤差色は中心面モードで利用できます。膜へ中心面の距離を流用しません。")
        if not math.isfinite(target_opacity) or not 0 <= target_opacity <= 1:
            raise ValueError("target_opacity must lie in [0,1]")
        import ipywidgets as widgets
        from tri_mesh_viewer import TriMeshViewer, RawMesh
        from inverse_design_batch_visualization_data import surface_arrays

        self.scene = scene
        self.surface_mode = surface_mode
        self.color_mode = color_mode
        self.vmin, self.vmax = float(vmin), vmax
        self.closed = False
        self._changing = False
        self._widgets_module = widgets
        self._Viewer, self._RawMesh = TriMeshViewer, RawMesh
        self._surface_arrays = surface_arrays
        self._observers, self._clicks = [], []
        self._surfaces = {}
        self._render_errors = {}
        self.parts = {p["part_id"]: p for p in scene["parts"]}
        self._unavailable_modes = set()
        if not any(p.get("valid") and {"upper_vertices", "lower_vertices"}.issubset(p.get("available_arrays", []))
                   for p in scene["parts"]):
            self._unavailable_modes.update(("both", "upper", "lower"))
        self._mode_notice = ""
        if surface_mode in self._unavailable_modes:
            raise ValueError("保存済みの上下膜配列がないため、中心面だけを選択できます。")
        available = [p for p in scene["parts"] if p.get("valid") and p.get("vertices") is not None]
        if not available:
            raise ValueError("表示可能な保存形状がありません。読込診断を確認してください。")
        self.visible = {p["part_id"]: bool(p.get("valid")) for p in scene["parts"]}
        self.colors = {p["part_id"]: p.get("color", _color(p["part_id"])) for p in scene["parts"]}
        self.error_available = allow_error_color and any(p.get("target") is not None for p in available)
        self.allow_error_color = allow_error_color
        self.part_target_overlay = part_target_overlay
        self.part_target_views = {}
        if color_mode == "error" and not self.error_available:
            raise ValueError("誤差色に必要な対応パーツ目標がありません。パーツ色で読込診断を確認してください。")
        all_vertices = [p["vertices"] for p in available]
        if surface_mode != "mid_surface":
            for part in available:
                try:
                    all_vertices.extend(v for label, v, f in surface_arrays(part, surface_mode))
                except ValueError as error:
                    self._render_errors[(part["part_id"], surface_mode)] = str(error)
        original = scene.get("original_target")
        if original is not None:
            all_vertices.append(original["vertices"])
        if part_target_overlay:
            all_vertices.extend(p["target"][0] for p in available if p.get("target") is not None)
        box_vertices, box_faces = _box_geometry(all_vertices)
        self.viewer = TriMeshViewer(RawMesh(box_vertices, box_faces, normals=_normals(box_vertices, box_faces)),
                                    width=int(width), height=int(height))
        self.viewer.currMesh.visible = False
        self.viewer.cam.position = [0., 0., 9.]
        self.viewer.controls.target = [0., 0., 0.]
        self.viewer.scene.background = "#fafafa"
        self.viewer.renderer.layout = widgets.Layout(width="100%")
        self.viewer.renderer.add_class("inflatables-renderer")
        self.render_transform = {"translation": list(self.viewer.objects.position),
                                 "scale": list(self.viewer.objects.scale),
                                 "applies_to": "all objects in one parent group; display only"}
        scene["render_transform"] = self.render_transform
        self.initial_camera = self.viewer.getCameraParams()
        self.target_view = None
        if original is not None:
            self.target_view = self._new_view(original["vertices"], original["faces"])
            self.target_view.currMesh.material = self._target_material(float(target_opacity))
            self.target_view.currMesh.renderOrder = 2
            self.target_view.meshes.visible = bool(show_target)
        self._make_controls(widgets, show_target, target_opacity)
        self.set_surface_mode(surface_mode)
        scene["backend"] = "MeshFEM TriMeshViewer / pythreejs / ipywidgets"

    def _new_view(self, vertices, faces):
        mesh = self._RawMesh(vertices, faces, normals=_normals(vertices, faces))
        view = self._Viewer(mesh, superView=self.viewer)
        # The subview's meshes are attached to the parent's group, not the
        # subview's independently normalized objects group. Explicit identities
        # on geometry groups make that shared-transform contract inspectable.
        view.meshes.position = [0., 0., 0.]
        view.meshes.scale = [1., 1., 1.]
        return view

    def _target_material(self, opacity):
        import pythreejs
        return pythreejs.MeshLambertMaterial(color="#999999", side="DoubleSide", transparent=True,
                                             opacity=opacity, depthWrite=False, depthTest=True)

    def _observe(self, widget, callback):
        widget.observe(callback, names="value")
        self._observers.append((widget, callback))

    def _click(self, button, callback):
        button.on_click(callback)
        self._clicks.append((button, callback))

    def _make_controls(self, widgets, show_target, opacity):
        self.surface_control = widgets.Dropdown(description="表示面", options=[(v, k) for k, v in SURFACE_LABELS.items() if k not in self._unavailable_modes],
                                                value=self.surface_mode)
        self.color_control = widgets.Dropdown(description="色", options=self._mid_color_options(),
                                              value=self.color_mode)
        self.target_control = widgets.Checkbox(description="未分割目標面", value=bool(show_target and self.target_view is not None),
                                               disabled=self.target_view is None, indent=False)
        self.opacity_control = widgets.FloatSlider(description="目標不透明度", min=0., max=1., step=.05,
                                                   value=float(opacity), continuous_update=False,
                                                   disabled=self.target_view is None)
        target_controls = [self.target_control, self.opacity_control]
        if self.part_target_overlay:
            self.part_target_control = widgets.Checkbox(
                description="対応目標面", indent=False,
                disabled=not any(p.get("target") is not None for p in self.parts.values()),
            )
            self._observe(self.part_target_control, self._part_target_changed)
            target_controls.insert(1, self.part_target_control)
        self.show_all_button = widgets.Button(description="全表示")
        self.hide_all_button = widgets.Button(description="全非表示")
        self.reset_button = widgets.Button(description="カメラをリセット")
        self.message = widgets.HTML()
        self.legend = widgets.HTML()
        self.table = widgets.HTML()
        self.part_controls = {}
        controls = []
        for part in self.scene["parts"]:
            pid = part["part_id"]
            checkbox = widgets.Checkbox(description=pid, value=self.visible[pid],
                                        disabled=not part.get("valid", False), indent=False,
                                        layout=widgets.Layout(width="auto", margin="0 14px 0 0"))
            self.part_controls[pid] = checkbox
            self._observe(checkbox, lambda change, pid=pid: self.set_visible(pid, change["new"]))
            controls.append(checkbox)
        self._observe(self.surface_control, lambda change: self._mode_changed(change["new"]))
        self._observe(self.color_control, lambda change: self._color_changed(change["new"]))
        self._observe(self.target_control, lambda change: self.set_target_visible(change["new"]))
        self._observe(self.opacity_control, lambda change: self.set_target_opacity(change["new"]))
        self._click(self.show_all_button, lambda button: self.show_all())
        self._click(self.hide_all_button, lambda button: self.hide_all())
        self._click(self.reset_button, lambda button: self.reset_camera())
        self.widget = widgets.VBox([
            widgets.HTML("<style>.inflatables-integrated-viewer .inflatables-renderer canvas"
                         "{max-width:100% !important;height:auto !important;}"
                         ".jp-OutputArea-output:has(>.inflatables-integrated-viewer),"
                         ".output_subarea:has(>.inflatables-integrated-viewer)"
                         "{min-width:0 !important;flex:1 1 0% !important;}"
                         ".inflatables-integrated-viewer{min-width:0;max-width:100%;}</style>"
                         "<b>保存結果の統合表示</b> — 回転：ドラッグ、拡大：ホイール。境界固定の独立パーツであり、接合後の解析ではありません。"),
            widgets.Box([self.surface_control, self.color_control], layout=widgets.Layout(display="flex", flex_flow="row wrap")),
            widgets.Box([self.show_all_button, self.hide_all_button, self.reset_button], layout=widgets.Layout(display="flex", flex_flow="row wrap")),
            widgets.Box(controls, layout=widgets.Layout(display="flex", flex_flow="row wrap")),
            widgets.Box(target_controls, layout=widgets.Layout(display="flex", flex_flow="row wrap")), self.message, self.legend,
            self.viewer.renderer, self.table,
        ])
        self.widget.add_class("inflatables-integrated-viewer")

    def _mid_color_options(self):
        if not self.allow_error_color:
            return [("パーツ色", "part")]
        return ([("パーツ色", "part"), ("誤差色", "error")] if self.error_available
                else [("パーツ色（対応目標がありません）", "part")])

    def _part_target_changed(self, change):
        visible = change["new"]
        if visible and not self.part_target_views:
            for pid, part in self.parts.items():
                if part.get("target") is None:
                    continue
                view = self._new_view(*part["target"])
                material = self._target_material(.4)
                material.color = self.colors[pid]
                material.wireframe = True
                view.currMesh.material = material
                view.currMesh.renderOrder = 3
                self.part_target_views[pid] = view
        for pid, view in self.part_target_views.items():
            view.meshes.visible = visible and self.visible[pid]
        self._record_state()

    def _mode_changed(self, mode):
        if not self._changing:
            self.set_surface_mode(mode)

    def _color_changed(self, mode):
        if not self._changing:
            self.set_color_mode(mode)

    def _compute_distances(self):
        from inverse_design_batch_visualization import compute_display_distances
        compute_display_distances(self.scene, vmin=self.vmin, vmax=self.vmax,
                                  **self.scene.get("evaluation_options", {}))

    def _views_for(self, part):
        key = (part["part_id"], self.surface_mode)
        if key not in self._surfaces:
            try:
                self._surfaces[key] = [(label, self._new_view(vertices, faces))
                                       for label, vertices, faces in self._surface_arrays(part, self.surface_mode)
                                       if len(faces)]
            except (ValueError, KeyError, OSError) as error:
                self._render_errors[key] = str(error)
                self._surfaces[key] = []
        return self._surfaces[key]

    def _update_scene(self):
        if self.closed:
            raise RuntimeError("Viewer is closed")
        if self.color_mode == "error":
            self._compute_distances()
        from matplotlib import colormaps
        from vis.fields import ScalarField, DomainType
        limits = self.scene.get("color_range", (self.vmin, self.vmax or 1.))
        for groups in self._surfaces.values():
            for label, view in groups:
                view.meshes.visible = False
        for part in self.scene["parts"]:
            if not part.get("valid"):
                continue
            pid = part["part_id"]
            for label, view in self._views_for(part):
                distance = part.get("display_distances")
                if self.color_mode == "error" and distance is not None:
                    field = ScalarField(view.mesh, distance, domainType=DomainType.PER_VTX,
                                        colormap=colormaps["viridis"], vmin=limits[0], vmax=limits[1])
                    view.update(updateModelMatrix=False, scalarField=field)
                else:
                    if view.scalarField is not None:
                        view.update(updateModelMatrix=False, scalarField=None)
                    view.currMesh.material.color = self.colors[pid]
                view.meshes.visible = self.visible[pid]
        self._update_annotations()

    def _update_annotations(self):
        mode = SURFACE_LABELS[self.surface_mode]
        unit = self.scene.get("unit", "unspecified")
        target = self.scene.get("target_kind", "S_design")
        text = f"表示面：{_escape(mode)}。座標：{_escape(self.scene.get('coordinates', 'design'))}、距離単位：{_escape(unit)}。"
        if self._unavailable_modes:
            text += " 保存済みの有効な上下膜配列がないため、膜の表示は選択できません。"
        if self._mode_notice:
            text += " " + _escape(self._mode_notice)
        if self.surface_mode != "mid_surface":
            text += " 上下はsheet 0/1の対応です。中心面の誤差を膜へ流用しないため、このモードはパーツ色のみです。"
        if self.allow_error_color and not self.error_available:
            text += " 対応するパーツ目標がないため誤差色は利用できません。"
        text += " 表の主指標は保存中心面の面積サンプル統計であり、表示用の頂点距離とは別です。"
        if self.target_view is None:
            text += " <b>元の未分割目標面は利用できません。読込診断を確認してください。</b>"
        if self._render_errors:
            text += " <b>表示できない面：</b>" + "; ".join(_escape(f"{pid}/{m}: {reason}") for (pid, m), reason in self._render_errors.items())
        if self.part_target_overlay and self.scene.get("diagnostics"):
            text += " " + " ".join(_escape(item["message"]) for item in self.scene["diagnostics"])
        self.message.value = text
        if self.color_mode == "error":
            limits = self.scene.get("color_range", (0., 1.))
            clipped = self.scene.get("color_clipped_count", 0)
            self.legend.value = (f"<div>中心面頂点 → 対応する {_escape(target)} 三角形面への符号なし距離："
                                 f"{_number(limits[0])} ～ {_number(limits[1])} {_escape(unit)}（全パーツ共通）</div>"
                                 "<div style='height:16px;max-width:520px;background:linear-gradient(to right,#440154,#3b528b,#21918c,#5ec962,#fde725)'></div>"
                                 f"<div>頂点間の色補間は描画上の近似。範囲外でクリップされた頂点数：{_escape(clipped)}。</div>")
        else:
            self.legend.value = "　".join(f"<span style='color:{self.colors[p['part_id']]}'>■</span> {_escape(p['part_id'])}"
                                          for p in self.scene["parts"])
        self.table.value = self._metrics_table()
        self._record_state()

    def _metrics_table(self):
        rows = []
        for part in self.scene["parts"]:
            record = part.get("record", {})
            metrics = part.get("metrics") or {}
            forward, reverse = metrics.get("forward") or {}, metrics.get("reverse") or {}
            convergence = record.get("convergence") or {}
            convergence = convergence.get("status", "unknown") if isinstance(convergence, dict) else convergence
            fabrication = record.get("fabrication") or {}
            fabrication = fabrication.get("status", "unknown") if isinstance(fabrication, dict) else fabrication
            diagnostics = part.get("diagnostics", [])
            reason = part.get("reason") or "; ".join(str(d.get("message", d)) if isinstance(d, dict) else str(d) for d in diagnostics)
            context = metrics.get("evaluation_context") or {}
            weight = record.get("final_fitting_weight", context.get("fitting_weight"))
            sampling = f"n={metrics.get('sample_count', 'unknown')}, seed={metrics.get('seed', 'unknown')}"
            boundary = record.get("boundary_conditions", context.get("boundary_conditions", "unknown"))
            values = [part["part_id"], "mid_surface", part.get("target_kind", self.scene.get("target_kind", "S_design")),
                      self.scene.get("unit", "unspecified"), *[_number(forward.get(k)) for k in ("rms", "p95", "sample_max")],
                      _number(reverse.get("rms")), part.get("metrics_source", "unavailable"),
                      sampling, _number(weight), boundary, record.get("status", "unknown"), convergence, fabrication,
                      part.get("final_stage", "unknown"), reason]
            rows.append("<tr>" + "".join(f"<td style='padding:4px;border-bottom:1px solid #ddd'>{_escape(x)}</td>" for x in values) + "</tr>")
        columns = ["ID", "評価面", "目標", "単位", "RMS →", "p95 →", "標本最大 →", "RMS ←", "指標の由来",
                   "面積サンプル", "最終吸引重み", "固定境界条件", "処理状態", "収束", "製作", "最終段階", "診断／不足理由"]
        aggregate = self.scene.get("aggregate") or {}
        groups = aggregate.get("groups") or []
        coverage = groups[0].get("target_area_coverage") if len(groups) == 1 else None
        missing = aggregate.get("missing_part_ids", [])
        footer = (f"このrunの評価可能な全パーツの集計（表示切替に依存しません）：RMS → {_number(aggregate.get('forward_rms'))}、"
                  f"RMS ← {_number(aggregate.get('reverse_rms'))}。目標面積率：{_number(coverage * 100 if coverage is not None else None)} %。"
                  f"未評価ID：{_escape(', '.join(map(str, missing)) or 'なし')}。全体p95は算出していません。")
        return ("<div style='overflow:auto'><table style='border-collapse:collapse;font-size:12px;text-align:left'><thead><tr>"
                + "".join(f"<th style='padding:4px'>{_escape(c)}</th>" for c in columns)
                + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div><p>" + footer + "</p>")

    def set_visible(self, part_id, visible):
        if part_id not in self.parts:
            raise KeyError(part_id)
        self.visible[part_id] = bool(visible) and bool(self.parts[part_id].get("valid"))
        for (pid, mode), groups in self._surfaces.items():
            if pid == part_id:
                for label, view in groups:
                    view.meshes.visible = self.visible[part_id] and mode == self.surface_mode
        if part_id in self.part_target_views:
            self.part_target_views[part_id].meshes.visible = self.visible[part_id] and self.part_target_control.value
        control = self.part_controls[part_id]
        if control.value != self.visible[part_id]:
            control.value = self.visible[part_id]
        self._record_state()

    def show_all(self):
        for pid in self.parts:
            self.set_visible(pid, True)

    def hide_all(self):
        for pid in self.parts:
            self.set_visible(pid, False)

    def set_target_visible(self, visible):
        if self.target_view is not None:
            self.target_view.meshes.visible = bool(visible)
        if self.target_control.value != bool(visible):
            self.target_control.value = bool(visible)
        self._record_state()

    def set_target_opacity(self, opacity):
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("opacity must lie in [0,1]")
        if self.target_view is not None:
            self.target_view.currMesh.material.opacity = float(opacity)
        if self.opacity_control.value != float(opacity):
            self.opacity_control.value = float(opacity)
        self._record_state()

    def set_surface_mode(self, mode):
        if mode == "membranes":
            mode = "both"
        if mode not in SURFACE_LABELS:
            raise ValueError(mode)
        if mode in self._unavailable_modes:
            raise ValueError("保存済みの有効な上下膜配列がないため、この表示面は利用できません。")
        previous_mode = self.surface_mode
        self.surface_mode = mode
        self._changing = True
        try:
            self.surface_control.value = mode
            if mode != "mid_surface":
                self.color_mode = "part"
                self.color_control.options = [("パーツ色（膜の誤差は未実装）", "part")]
                self.color_control.value = "part"
            else:
                self.color_control.options = self._mid_color_options()
                self.color_control.value = self.color_mode
        finally:
            self._changing = False
        self._update_scene()
        if mode != "mid_surface" and not any(self._surfaces.get((p["part_id"], mode)) for p in self.scene["parts"] if p.get("valid")):
            self._unavailable_modes.update(("both", "upper", "lower"))
            self.surface_mode = previous_mode if previous_mode not in self._unavailable_modes else "mid_surface"
            self._mode_notice = "要求した膜表示は検証に失敗したため、中心面へ戻しました。診断を確認してください。"
            self._changing = True
            try:
                self.surface_control.options = [(SURFACE_LABELS["mid_surface"], "mid_surface")]
                self.surface_control.value = "mid_surface"
                self.color_control.options = self._mid_color_options()
                self.color_control.value = "part"
            finally:
                self._changing = False
            self._update_scene()

    def set_color_mode(self, mode):
        if mode not in ("part", "error"):
            raise ValueError(mode)
        if mode == "error" and self.surface_mode != "mid_surface":
            raise ValueError("誤差色は中心面モードのみです。")
        if mode == "error" and not self.error_available:
            raise ValueError("対応するパーツ目標がないため誤差色は利用できません。")
        self.color_mode = mode
        if self.color_control.value != mode:
            self._changing = True
            self.color_control.value = mode
            self._changing = False
        self._update_scene()

    def reset_camera(self):
        vertices = [p["vertices"] for p in self.scene["parts"] if p.get("valid")]
        for part in self.scene["parts"]:
            for key in ("upper_vertices", "lower_vertices"):
                if part.get(key) is not None:
                    vertices.append(part[key])
        if self.scene.get("original_target") is not None:
            vertices.append(self.scene["original_target"]["vertices"])
        if self.part_target_overlay:
            vertices.extend(p["target"][0] for p in self.parts.values() if p.get("target") is not None)
        points = np.vstack(vertices)
        low, high = points.min(axis=0), points.max(axis=0)
        scale = float(self.viewer.objects.scale[0])
        center = (low + high) / 2 * scale + np.asarray(self.viewer.objects.position)
        radius = float(np.linalg.norm(high - low) / 2 * scale)
        # Fit all known surfaces, including currently hidden parts and membranes.
        half_fov = math.radians(float(self.viewer.cam.fov)) / 2
        aspect = float(self.viewer.renderer.width) / max(float(self.viewer.renderer.height), 1)
        half_fov = min(half_fov, math.atan(math.tan(half_fov) * aspect))
        distance = max(radius / math.sin(half_fov) * 1.1, .2)
        self.viewer.setCameraParams((tuple(center + [0, 0, distance]), [0., 1., 0.], tuple(center)))
        self._record_state()

    def _record_state(self):
        self.scene["viewer_state"] = {
            "surface_mode": self.surface_mode, "color_mode": self.color_mode,
            "visible_part_ids": [pid for pid, visible in self.visible.items() if visible],
            "show_target": bool(self.target_view is not None and self.target_view.meshes.visible),
            "target_opacity": self.opacity_control.value,
            "color_range": self.scene.get("color_range"), "part_colors": dict(self.colors),
            "camera": self.viewer.getCameraParams(),
        }
        if self.part_target_overlay:
            self.scene["viewer_state"]["show_part_targets"] = self.part_target_control.value

    def close(self):
        """Unregister callbacks and close the complete owned widget graph once."""
        if self.closed:
            return
        self.closed = True
        for widget, callback in self._observers:
            widget.unobserve(callback, names="value")
        for button, callback in self._clicks:
            button.on_click(callback, remove=True)
        self._observers.clear()
        self._clicks.clear()
        widgets = self._widgets_module
        found = {}

        def collect(value):
            if isinstance(value, widgets.Widget):
                if id(value) in found:
                    return
                found[id(value)] = value
                for name in value.traits(sync=True):
                    collect(getattr(value, name))
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

        collect(self.widget)
        # Stashed GPU buffers and alternative materials may not be connected to
        # the current scene graph, so include them before closing all widgets.
        views = [self.viewer] + [view for group in self._surfaces.values() for label, view in group]
        views.extend(self.part_target_views.values())
        if self.target_view is not None:
            views.append(self.target_view)
        for view in views:
            collect(view.bufferAttributeStash)
            collect(view.materialLibrary.materials)
            collect(view.objects)
            if view.currMesh is not None:
                try:
                    view.currMesh.geometry.exec_three_obj_method("dispose")
                except Exception:
                    pass
        for widget in reversed(list(found.values())):
            widget.close()
        self._surfaces.clear()
        self.part_target_views.clear()
        self.viewer.subViews.clear()


def build_integrated_viewer(scene_data, **options):
    """Build the existing pythreejs backend lazily and return its controller."""
    return IntegratedSavedViewer(scene_data, **options)
