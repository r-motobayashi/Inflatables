"""Record visualization geometry without changing the simulation state on replay."""

import numpy as np


class InflationPlayback:
    def __init__(self, sheet, max_frames, max_bytes=512 * 1024**2):
        vertices, faces, normals = sheet.visualizationGeometry()
        self.faces = np.array(faces, dtype=np.uint32, copy=True)
        frame_bytes = np.asarray(vertices).size * 4 + np.asarray(normals).size * 4
        if frame_bytes * max_frames + self.faces.nbytes > max_bytes:
            raise ValueError("Playback exceeds 512 MiB; increase iterations_per_output "
                             "or explicitly increase max_bytes.")
        self.frames = []
        self.iterations = []
        self.max_frames = max_frames
        self.capture(sheet, 0)

    def capture(self, sheet, iteration):
        vertices, faces, normals = sheet.visualizationGeometry()
        if not np.array_equal(faces, self.faces):
            raise ValueError("Playback requires unchanged mesh connectivity.")
        if len(self.frames) >= self.max_frames:
            raise ValueError("Playback frame capacity exceeded.")
        frame = tuple(np.array(a, dtype=np.float32, copy=True)
                      for a in (vertices, normals))
        if not all(np.isfinite(a).all() for a in frame):
            raise ValueError("Cannot record non-finite visualization geometry.")
        self.frames.append(frame)
        self.iterations.append(iteration)

    def show(self, width=768, height=640):
        import ipywidgets as widgets
        from tri_mesh_viewer import RawMesh, TriMeshViewer

        vertices, normals = self.frames[0]
        raw = RawMesh(vertices, self.faces, normals)
        viewer = TriMeshViewer(raw, width=width, height=height, wireframe=True)
        self.viewer = viewer
        # Keep a fixed model transform while frames change, including during zoom/rotation.
        self.play = widgets.Play(min=0, max=len(self.frames) - 1, interval=100)
        self.slider = widgets.IntSlider(min=0, max=len(self.frames) - 1,
                                        description="Frame", continuous_update=False)
        self.link = widgets.jslink((self.play, "value"), (self.slider, "value"))
        speed = widgets.Dropdown(options=[("0.25x", 400), ("0.5x", 200),
                                          ("1x", 100), ("2x", 50)],
                                 value=100, description="Speed")
        label = widgets.Label()
        first_vertices = self.frames[0][0]
        max_displacement = max(float(np.max(np.linalg.norm(v - first_vertices, axis=1)))
                               for v, _ in self.frames)
        summary = widgets.Label(value=(f"Recorded frames: {len(self.frames)}; "
                                       f"max displacement: {max_displacement:.6g}"))
        if max_displacement == 0:
            summary.value += " (No shape change recorded; reset and rerun simulation.)"

        def update(change):
            index = change["new"]
            vertices, normals = self.frames[index]
            raw.updateGeometry(vertices, self.faces, normals)
            viewer.update()
            displacement = float(np.max(np.linalg.norm(vertices - first_vertices, axis=1)))
            label.value = (f"Newton iterations: {self.iterations[index]}; "
                           f"displacement: {displacement:.6g}")

        self.slider.observe(update, names="value")
        speed.observe(lambda change: setattr(self.play, "interval", change["new"]),
                      names="value")
        update({"new": 0})
        return widgets.VBox([viewer.show(),
                             widgets.HBox([self.play, self.slider]), speed, label, summary])
