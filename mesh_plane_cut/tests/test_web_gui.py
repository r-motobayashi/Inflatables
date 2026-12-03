import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile
from test_cli import binary_msh


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mesh_plane_cut_web", PROJECT / "web" / "server.py")
WEB = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(WEB)


SIMPLE_MESH = b"""$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 -1 -1 0
2 1 -1 0
3 1 1 0
4 -1 1 0
$EndNodes
$Elements
2
1 2 0 1 2 3
2 2 0 1 3 4
$EndElements
"""


class WebGuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.token = "test-token"
        cutter = PROJECT / "build" / "mesh_plane_cut"
        cls.server = WEB.create_server("127.0.0.1", 0, cutter, cls.token, Path(cls.temporary.name))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temporary.cleanup()

    def request(self, path, *, data=None, headers=None):
        combined = {"X-Session-Token": self.token, **(headers or {})}
        return urlopen(Request(self.base + path, data=data, headers=combined), timeout=5)

    def test_static_page_and_token_protection(self):
        with urlopen(self.base + "/", timeout=5) as response:
            self.assertIn(b"Mesh Plane Cut", response.read())
        with self.assertRaises(HTTPError) as caught:
            urlopen(self.base + "/api/health", timeout=5)
        self.assertEqual(caught.exception.code, 403)
        with self.request("/api/health") as response:
            self.assertEqual(json.load(response), {"ok": True})
        with self.request("/api/example") as response:
            example = json.load(response)
        self.assertEqual(example["name"], "octahedron.msh")
        self.assertEqual(example["faceCount"], 8)

    def test_upload_cut_and_one_time_download(self):
        binary = binary_msh([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], [[0,1,2],[0,2,3]], ">")
        for mesh_bytes in (SIMPLE_MESH, binary):
            with self.request(
                "/api/mesh",
                data=mesh_bytes,
                headers={"Content-Type": "application/octet-stream", "X-Filename": "square.msh"},
            ) as response:
                mesh = json.load(response)
            self.assertEqual(mesh["vertexCount"], 4)
            self.assertEqual(mesh["faceCount"], 2)
            payload = json.dumps({"meshId": mesh["meshId"], "point": [0, 0, 0], "normal": [1, 0, 0]}).encode()
            with self.request(
                "/api/cut",
                data=payload,
                headers={"Content-Type": "application/json", "X-Source-Name": "square.msh"},
            ) as response:
                result = json.load(response)
            with self.request(f"/api/result/{result['resultId']}") as response:
                archive = response.read()
            with zipfile.ZipFile(io.BytesIO(archive)) as contents:
                self.assertEqual(sorted(contents.namelist()), ["cut_metadata.json", "negative.msh", "positive.msh"])
            with self.assertRaises(HTTPError) as caught:
                self.request(f"/api/result/{result['resultId']}")
            self.assertEqual(caught.exception.code, 404)

    def test_rejects_bad_mesh_and_parameters(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/api/mesh", data=b"bad", headers={"X-Filename": "bad.msh"})
        self.assertEqual(caught.exception.code, 400)


if __name__ == "__main__":
    unittest.main()

