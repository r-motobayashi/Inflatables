#!/usr/bin/env python3
"""Local browser UI server for mesh_plane_cut."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
import zipfile


PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(PROJECT_DIRECTORY))

from mesh_plane_cut_gui import cutter_command, read_msh22  # noqa: E402


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024


class ApplicationState:
    def __init__(self, cutter: Path, token: str, temporary_directory: Path) -> None:
        self.cutter = cutter
        self.token = token
        self.temporary_directory = temporary_directory
        self.meshes: dict[str, Path] = {}
        self.results: dict[str, tuple[str, bytes]] = {}
        self.lock = threading.Lock()


class MeshPlaneCutHandler(SimpleHTTPRequestHandler):
    server_version = "MeshPlaneCutWeb/1.0"

    @property
    def state(self) -> ApplicationState:
        return self.server.application_state  # type: ignore[attr-defined]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(STATIC_DIRECTORY), **kwargs)

    def log_message(self, format_string: str, *arguments) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), format_string % arguments))

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            if not self.authorized():
                return
            self.send_json({"ok": True})
            return
        if path == "/api/example":
            if not self.authorized():
                return
            try:
                example_path = PROJECT_DIRECTORY / "examples" / "octahedron.msh"
                self.send_json(self.register_mesh(example_path, example_path.name, copy_input=True))
            except Exception as error:
                self.send_json({"error": f"サンプル読み込みエラー: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if path.startswith("/api/result/"):
            if not self.authorized():
                return
            result_id = path.rsplit("/", 1)[-1]
            with self.state.lock:
                result = self.state.results.pop(result_id, None)
            if result is None:
                self.send_error(HTTPStatus.NOT_FOUND, "result not found or already downloaded")
                return
            filename, payload = result
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self.authorized():
            return
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/mesh":
                self.handle_mesh_upload()
            elif path == "/api/cut":
                self.handle_cut()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:
            self.send_json({"error": f"内部エラー: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def authorized(self) -> bool:
        if secrets.compare_digest(self.headers.get("X-Session-Token", ""), self.state.token):
            return True
        self.send_json({"error": "invalid session token"}, HTTPStatus.FORBIDDEN)
        return False

    def content_length(self, limit: int) -> int:
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError as error:
            raise ValueError("Content-Lengthが不正です") from error
        if length < 0 or length > limit:
            raise ValueError(f"データサイズは{limit // (1024 * 1024)} MiB以下にしてください")
        return length

    def handle_mesh_upload(self) -> None:
        length = self.content_length(MAX_UPLOAD_BYTES)
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise ValueError("アップロードが途中で終了しました")
        original_name = Path(self.headers.get("X-Filename", "input.msh")).name
        if not original_name.lower().endswith((".msh", ".msh2")):
            raise ValueError(".msh または .msh2 ファイルを選択してください")
        mesh_id = uuid.uuid4().hex
        mesh_path = self.state.temporary_directory / f"{mesh_id}.msh"
        mesh_path.write_bytes(payload)
        self.send_json(self.register_mesh(mesh_path, original_name, mesh_id=mesh_id))

    def register_mesh(
        self,
        source_path: Path,
        original_name: str,
        *,
        mesh_id: str | None = None,
        copy_input: bool = False,
    ) -> dict:
        mesh_id = mesh_id or uuid.uuid4().hex
        mesh_path = self.state.temporary_directory / f"{mesh_id}.msh"
        if copy_input:
            mesh_path.write_bytes(source_path.read_bytes())
        try:
            vertices, faces = read_msh22(mesh_path)
        except Exception:
            mesh_path.unlink(missing_ok=True)
            raise
        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
        diagonal = float(((maximum - minimum) ** 2).sum() ** 0.5)
        if not math.isfinite(diagonal) or diagonal <= 0:
            mesh_path.unlink(missing_ok=True)
            raise ValueError("メッシュのbounding boxが不正です")
        with self.state.lock:
            self.state.meshes[mesh_id] = mesh_path
        return {
            "meshId": mesh_id,
            "name": original_name,
            "vertexCount": int(vertices.shape[0]),
            "faceCount": int(faces.shape[0]),
            "vertices": vertices.reshape(-1).tolist(),
            "faces": faces.reshape(-1).tolist(),
            "minimum": minimum.tolist(),
            "maximum": maximum.tolist(),
        }

    def handle_cut(self) -> None:
        length = self.content_length(MAX_JSON_BYTES)
        try:
            request = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("切断パラメータJSONが不正です") from error
        mesh_id = request.get("meshId")
        with self.state.lock:
            mesh_path = self.state.meshes.get(mesh_id)
        if mesh_path is None:
            raise ValueError("入力メッシュが見つかりません。再度読み込んでください")
        point = finite_vector(request.get("point"), "point")
        normal = finite_vector(request.get("normal"), "normal")
        if sum(value * value for value in normal) == 0:
            raise ValueError("normalは零ベクトルにできません")
        if not self.state.cutter.is_file():
            raise ValueError(f"mesh_plane_cut実行ファイルが見つかりません: {self.state.cutter}")
        result_id = uuid.uuid4().hex
        output_directory = self.state.temporary_directory / f"output-{result_id}"
        command = cutter_command(self.state.cutter, mesh_path, output_directory, point, normal)
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "切断処理に失敗しました"
            raise ValueError(detail)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output_zip:
            for file_path in sorted(output_directory.iterdir()):
                output_zip.write(file_path, file_path.name)
        source_stem = Path(self.headers.get("X-Source-Name", "mesh")).stem
        filename = f"{safe_stem(source_stem)}_cut.zip"
        with self.state.lock:
            self.state.results[result_id] = (filename, archive.getvalue())
        self.send_json(
            {
                "resultId": result_id,
                "filename": filename,
                "message": completed.stdout.strip(),
            }
        )

    def send_json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def finite_vector(value, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name}は3要素の配列にしてください")
    try:
        converted = [float(component) for component in value]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}の値が不正です") from error
    if not all(math.isfinite(component) for component in converted):
        raise ValueError(f"{name}は有限値にしてください")
    return converted


def safe_stem(value: str) -> str:
    filtered = "".join(character for character in value if character.isalnum() or character in "-_")
    return filtered[:80] or "mesh"


def create_server(host: str, port: int, cutter: Path, token: str, temporary_directory: Path):
    server = ThreadingHTTPServer((host, port), MeshPlaneCutHandler)
    server.application_state = ApplicationState(cutter, token, temporary_directory)
    return server


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mesh_plane_cut local browser UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--cutter", type=Path, default=PROJECT_DIRECTORY / "build" / "mesh_plane_cut")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.host not in {"127.0.0.1", "localhost", "::1"}:
        print("安全のためhostはloopbackアドレスだけを指定できます", file=sys.stderr)
        return 2
    token = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="mesh-plane-cut-web-") as temporary:
        server = create_server(arguments.host, arguments.port, arguments.cutter.resolve(), token, Path(temporary))
        address, port = server.server_address[:2]
        url = f"http://{address}:{port}/?token={token}"
        print(f"Mesh Plane Cut Web: {url}", flush=True)
        print("終了するには、このターミナルで Control+C を押してください。", flush=True)
        if not arguments.no_browser:
            threading.Timer(0.35, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMesh Plane Cut Webを終了しました。")
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

