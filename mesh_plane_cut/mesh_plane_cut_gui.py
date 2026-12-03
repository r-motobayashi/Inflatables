#!/usr/bin/env python3
"""Interactive plane selector for mesh_plane_cut."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Sequence

import numpy as np


def read_msh22(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read MSH 2.2 ASCII or binary triangles for GUI and browser previews."""
    with path.open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size

        def line():
            while True:
                raw = stream.readline()
                if not raw:
                    raise ValueError("MSHが途中で終了しています")
                try:
                    text = raw.decode("ascii").strip()
                except UnicodeDecodeError as error:
                    raise ValueError("MSHのテキスト行が不正です") from error
                if text:
                    return text

        def expect(token):
            if line() != token:
                raise ValueError(f"{token} が必要です。追加sectionは未対応です")

        def exact(size):
            if size > file_size - stream.tell():
                raise ValueError("バイナリMSHのデータが途中で終了しています")
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("バイナリMSHのデータが途中で終了しています")
            return data

        def newline():
            char = stream.read(1)
            if char == b"\r":
                char = stream.read(1)
            if char != b"\n":
                raise ValueError("バイナリMSHデータの末尾に改行が必要です")

        def count():
            value = int(line())
            if value <= 0 or value > min(2147483647, file_size - stream.tell()):
                raise ValueError("MSHの頂点数または要素数が不正です")
            return value

        expect("$MeshFormat")
        header = line().split()
        if header not in (["2.2", "0", "8"], ["2.2", "1", "8"]):
            raise ValueError("MSH 2.2 ASCII / バイナリ（座標8 byte）のみ読み込めます")
        binary = header[1] == "1"
        endian = "<"
        if binary:
            marker = exact(4)
            if marker == struct.pack(">i", 1):
                endian = ">"
            elif marker != struct.pack("<i", 1):
                raise ValueError("バイナリMSHのバイト順マーカーが不正です")
            newline()
        expect("$EndMeshFormat")
        expect("$Nodes")
        vertex_count = count()
        vertices = np.empty((vertex_count, 3), dtype=float)
        for index in range(vertex_count):
            if binary:
                record = struct.unpack(endian + "i3d", exact(28))
                node_id, coordinates = record[0], record[1:]
            else:
                fields = line().split()
                if len(fields) != 4:
                    raise ValueError("頂点行にはIDと3座標が必要です")
                node_id, coordinates = int(fields[0]), fields[1:]
            if node_id != index + 1:
                raise ValueError("頂点IDは1からの連番である必要があります")
            vertices[index] = coordinates
        if binary:
            newline()
        expect("$EndNodes")
        expect("$Elements")
        face_count = count()
        faces = np.empty((face_count, 3), dtype=int)
        block_remaining = 0
        tag_count = 0
        for index in range(face_count):
            if binary:
                if block_remaining == 0:
                    element_type, block_remaining, tag_count = struct.unpack(endian + "3i", exact(12))
                    if element_type != 2 or not 0 < block_remaining <= face_count - index or tag_count < 0:
                        raise ValueError("バイナリMSHの三角形要素ブロックが不正です")
                element_id = struct.unpack(endian + "i", exact(4))[0]
                exact(4 * tag_count)
                references = struct.unpack(endian + "3i", exact(12))
                block_remaining -= 1
            else:
                fields = line().split()
                if len(fields) < 6 or int(fields[1]) != 2:
                    raise ValueError("type 2の三角形要素だけを読み込めます")
                element_id, tag_count = int(fields[0]), int(fields[2])
                if tag_count < 0 or len(fields) != 6 + tag_count:
                    raise ValueError("要素行のtag数が不正です")
                values = [int(value) for value in fields[3:]]
                references = values[tag_count:]
            if element_id != index + 1:
                raise ValueError("要素IDは1からの連番である必要があります")
            faces[index] = np.asarray(references) - 1
        if binary:
            newline()
        expect("$EndElements")
        if stream.read().strip():
            raise ValueError("末尾の追加sectionは未対応です")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= vertex_count:
        raise ValueError("非有限座標または不正な頂点参照があります")
    return vertices, faces


def normal_from_angles(azimuth_degrees: float, elevation_degrees: float) -> np.ndarray:
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    cosine = math.cos(elevation)
    return np.array(
        [cosine * math.cos(azimuth), cosine * math.sin(azimuth), math.sin(elevation)],
        dtype=float,
    )


def plane_geometry(
    center: np.ndarray,
    diagonal: float,
    normal: np.ndarray,
    offset_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    point = center + offset_fraction * diagonal * normal
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, normal))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, helper)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    half_size = 0.65 * diagonal
    corners = np.array(
        [
            point - half_size * first - half_size * second,
            point + half_size * first - half_size * second,
            point + half_size * first + half_size * second,
            point - half_size * first + half_size * second,
        ]
    )
    return point, corners


def cutter_command(
    executable: Path,
    input_path: Path,
    output_path: Path,
    point: Sequence[float],
    normal: Sequence[float],
) -> list[str]:
    return [
        str(executable),
        "--input",
        str(input_path),
        "--point",
        *(format(float(value), ".17g") for value in point),
        "--normal",
        *(format(float(value), ".17g") for value in normal),
        "--output-dir",
        str(output_path),
    ]


class PlaneCutApp:
    def __init__(self, root, executable: Path, initial_input: Path | None) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.root = root
        self.executable = executable
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.vertices: np.ndarray | None = None
        self.faces: np.ndarray | None = None
        self.center = np.zeros(3)
        self.diagonal = 1.0
        self.preview_job = None

        root.title("Mesh Plane Cut")
        root.geometry("1180x780")
        root.minsize(900, 620)

        controls = ttk.Frame(root, padding=10)
        controls.pack(side=tk.LEFT, fill=tk.Y)
        plot_frame = ttk.Frame(root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.input_value = tk.StringVar()
        self.output_value = tk.StringVar()
        self.status_value = tk.StringVar(value="MSHファイルを選択してください")
        self.azimuth_value = tk.DoubleVar(value=0.0)
        self.elevation_value = tk.DoubleVar(value=0.0)
        self.offset_value = tk.DoubleVar(value=0.0)

        ttk.Label(controls, text="入力メッシュ").pack(anchor=tk.W)
        ttk.Entry(controls, textvariable=self.input_value, width=38).pack(fill=tk.X, pady=(2, 4))
        ttk.Button(controls, text="MSHを開く…", command=self.choose_input).pack(fill=tk.X)

        ttk.Separator(controls).pack(fill=tk.X, pady=12)
        ttk.Label(controls, text="切断面の向き", font=("", 13, "bold")).pack(anchor=tk.W)
        self.azimuth_label = ttk.Label(controls)
        self.azimuth_label.pack(anchor=tk.W, pady=(8, 0))
        ttk.Scale(
            controls,
            from_=-180,
            to=180,
            variable=self.azimuth_value,
            command=self.schedule_preview,
            length=280,
        ).pack(fill=tk.X)
        self.elevation_label = ttk.Label(controls)
        self.elevation_label.pack(anchor=tk.W, pady=(8, 0))
        ttk.Scale(
            controls,
            from_=-90,
            to=90,
            variable=self.elevation_value,
            command=self.schedule_preview,
            length=280,
        ).pack(fill=tk.X)

        ttk.Label(controls, text="切断面の位置", font=("", 13, "bold")).pack(anchor=tk.W, pady=(16, 0))
        self.offset_label = ttk.Label(controls)
        self.offset_label.pack(anchor=tk.W, pady=(8, 0))
        ttk.Scale(
            controls,
            from_=-0.75,
            to=0.75,
            variable=self.offset_value,
            command=self.schedule_preview,
            length=280,
        ).pack(fill=tk.X)
        ttk.Button(controls, text="平面を中央へ戻す", command=self.reset_plane).pack(fill=tk.X, pady=(8, 0))

        ttk.Separator(controls).pack(fill=tk.X, pady=12)
        ttk.Label(controls, text="出力フォルダ").pack(anchor=tk.W)
        ttk.Entry(controls, textvariable=self.output_value, width=38).pack(fill=tk.X, pady=(2, 4))
        ttk.Button(controls, text="保存先を選ぶ…", command=self.choose_output).pack(fill=tk.X)
        ttk.Button(controls, text="この平面で切断して保存", command=self.run_cut).pack(fill=tk.X, pady=(12, 0))
        ttk.Label(controls, textvariable=self.status_value, wraplength=290).pack(anchor=tk.W, pady=(12, 0))
        ttk.Label(
            controls,
            text="赤: positive  青: negative  黄: 平面を横切る面\n半透明の緑: 選択した切断面",
            foreground="#444444",
        ).pack(anchor=tk.W, pady=(12, 0))

        self.figure = Figure(figsize=(8, 7), dpi=100)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.draw()
        NavigationToolbar2Tk(self.canvas, plot_frame).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        if initial_input is not None:
            self.load_input(initial_input)

    def choose_input(self) -> None:
        selected = self.filedialog.askopenfilename(
            title="MSH 2.2（ASCII / バイナリ）ファイルを選択",
            filetypes=[("Gmsh mesh", "*.msh *.msh2"), ("All files", "*")],
        )
        if selected:
            self.load_input(Path(selected))

    def choose_output(self) -> None:
        selected = self.filedialog.asksaveasfilename(
            title="新しく作成する出力フォルダ名を指定",
            initialfile="mesh_cut_output",
            confirmoverwrite=False,
        )
        if selected:
            self.output_value.set(selected)

    def load_input(self, path: Path) -> None:
        try:
            vertices, faces = read_msh22(path)
        except Exception as error:
            self.messagebox.showerror("読み込みエラー", str(error))
            return
        self.vertices = vertices
        self.faces = faces
        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
        self.center = 0.5 * (minimum + maximum)
        self.diagonal = float(np.linalg.norm(maximum - minimum))
        if not self.diagonal > 0:
            self.messagebox.showerror("読み込みエラー", "bounding boxの大きさが0です")
            return
        self.input_value.set(str(path.resolve()))
        self.output_value.set(str(path.resolve().parent / f"{path.stem}_cut"))
        self.offset_value.set(0.0)
        self.status_value.set(f"{len(vertices):,}頂点 / {len(faces):,}三角形を読み込みました")
        self.update_preview()

    def reset_plane(self) -> None:
        self.azimuth_value.set(0.0)
        self.elevation_value.set(0.0)
        self.offset_value.set(0.0)
        self.update_preview()

    def current_plane(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normal = normal_from_angles(self.azimuth_value.get(), self.elevation_value.get())
        point, corners = plane_geometry(self.center, self.diagonal, normal, self.offset_value.get())
        return point, normal, corners

    def schedule_preview(self, _value=None) -> None:
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(60, self.update_preview)

    def update_preview(self, _value=None) -> None:
        self.preview_job = None
        self.azimuth_label.configure(text=f"方位角: {self.azimuth_value.get():.1f}°")
        self.elevation_label.configure(text=f"仰角: {self.elevation_value.get():.1f}°")
        self.offset_label.configure(text=f"中心からの距離: {self.offset_value.get() * self.diagonal:.6g}")
        if self.vertices is None or self.faces is None:
            return
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        point, normal, corners = self.current_plane()
        triangles = self.vertices[self.faces]
        distances = np.einsum("fvc,c->fv", triangles - point, normal)
        positive = np.all(distances >= 0, axis=1)
        negative = np.all(distances <= 0, axis=1)
        colors = np.empty((len(self.faces), 4))
        colors[positive] = (0.86, 0.20, 0.16, 0.78)
        colors[negative] = (0.12, 0.35, 0.82, 0.78)
        colors[~(positive | negative)] = (0.98, 0.68, 0.12, 0.95)

        elevation, azimuth = self.axes.elev, self.axes.azim
        self.axes.clear()
        self.axes.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none"))
        self.axes.add_collection3d(
            Poly3DCollection([corners], facecolors=(0.12, 0.70, 0.35, 0.25), edgecolors=(0.0, 0.35, 0.15, 0.9))
        )
        radius = 0.55 * self.diagonal
        self.axes.set_xlim(self.center[0] - radius, self.center[0] + radius)
        self.axes.set_ylim(self.center[1] - radius, self.center[1] + radius)
        self.axes.set_zlim(self.center[2] - radius, self.center[2] + radius)
        self.axes.set_box_aspect((1, 1, 1))
        self.axes.view_init(elev=elevation, azim=azimuth)
        self.axes.set_xlabel("X")
        self.axes.set_ylabel("Y")
        self.axes.set_zlabel("Z")
        self.axes.set_title(f"positive {positive.sum():,} / negative {negative.sum():,} / crossing {(~(positive | negative)).sum():,}")
        self.canvas.draw_idle()

    def run_cut(self) -> None:
        if self.vertices is None:
            self.messagebox.showwarning("入力なし", "先にMSHファイルを開いてください")
            return
        input_path = Path(self.input_value.get()).expanduser()
        output_path = Path(self.output_value.get()).expanduser()
        if not str(output_path):
            self.messagebox.showwarning("保存先なし", "出力フォルダ名を指定してください")
            return
        if output_path.exists() or output_path.is_symlink():
            self.messagebox.showerror("保存先エラー", "出力フォルダが既に存在します。別の名前を指定してください")
            return
        if not self.executable.is_file():
            self.messagebox.showerror("実行ファイルなし", f"mesh_plane_cutが見つかりません:\n{self.executable}")
            return
        point, normal, _corners = self.current_plane()
        command = cutter_command(self.executable, input_path, output_path, point, normal)
        self.status_value.set("切断処理を実行中…")
        self.root.update_idletasks()
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "不明なエラー"
            self.status_value.set("切断に失敗しました")
            self.messagebox.showerror("切断エラー", detail)
            return
        self.status_value.set(completed.stdout.strip())
        self.messagebox.showinfo(
            "保存完了",
            f"切断結果を保存しました:\n{output_path}\n\n{completed.stdout.strip()}",
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mesh_plane_cutの視覚的な切断面選択GUI")
    parser.add_argument("input", nargs="?", type=Path, help="最初に開くMSH 2.2（ASCII / バイナリ）ファイル")
    parser.add_argument("--cutter", type=Path, help="mesh_plane_cut実行ファイル")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    script_directory = Path(__file__).resolve().parent
    executable = arguments.cutter or script_directory / "build" / "mesh_plane_cut"
    os.environ.setdefault("MPLCONFIGDIR", str(script_directory / "build" / ".matplotlib"))
    import tkinter as tk

    root = tk.Tk()
    PlaneCutApp(root, executable.resolve(), arguments.input)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
