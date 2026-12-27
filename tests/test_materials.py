"""Read each primitive back independently of the GLB writer."""

import json
import struct
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from mechmesh import PRESETS, generate_vehicle, mesh_to_glb_bytes, renderer
from mechmesh.cli import main
from mechmesh.generator import MATERIALS
from mechmesh.studio import create_server


def _decode(raw):
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20+size])
    binary = raw[28+size:]
    assert len(binary) == doc["buffers"][0]["byteLength"]

    def read(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view["byteOffset"]
        assert start % 4 == 0
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]]
        values = np.frombuffer(binary[start:start + view["byteLength"]], dtype=dtype)
        return values.reshape((acc["count"], 3) if acc["type"] == "VEC3" else (acc["count"],))

    return doc, read


@pytest.mark.parametrize("preset", PRESETS)
def test_split_preserves_triangles_normals_colors_and_emission(preset):
    mesh = generate_vehicle(preset)
    data = mesh_to_glb_bytes(mesh, split_materials=True)
    doc, read = _decode(data)
    ids = np.unique(mesh.material_ids)
    assert [m["name"] for m in doc["materials"]] == [MATERIALS[i][0] for i in ids]
    assert len(_decode(mesh_to_glb_bytes(mesh))[0]["materials"]) == 1
    for mid, prim in zip(ids, doc["meshes"][0]["primitives"], strict=True):
        mat = doc["materials"][prim["material"]]
        assert mat["name"] == MATERIALS[mid][0]
        inds = read(prim["indices"])
        attrs = prim["attributes"]
        pos = read(attrs["POSITION"])
        assert inds.dtype == np.uint16
        assert inds.max() < 65535
        assert np.array_equal(np.unique(inds), np.arange(len(pos)))
        expected = mesh.faces[mesh.material_ids == mid].ravel()
        np.testing.assert_array_equal(pos[inds], mesh.vertices[expected])
        np.testing.assert_array_equal(read(attrs["NORMAL"])[inds], mesh.normals[expected])
        colors = read(attrs["COLOR_0"])
        c = mesh.colors[expected]
        linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055)**2.4)
        np.testing.assert_allclose(colors[inds], linear, atol=1e-6)
        radiance = np.mean(colors * mesh.emissive[np.unique(expected), None], axis=0, dtype=np.float64)
        np.testing.assert_allclose(mat.get("emissiveFactor", [0]*3), radiance)
        assert bool(radiance.any()) == ("emissiveFactor" in mat)


def test_studio_and_cli_use_the_same_split_file(tmp_path):
    path = tmp_path / "example.glb"
    assert main(["export", "--preset", "mars-rover", "--split-materials", "-o", str(path)]) == 0
    raw = path.read_bytes()
    assert len(_decode(raw)[0]["materials"]) == 10
    with create_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/export.glb?preset=mars-rover&materials=split"
            with urllib.request.urlopen(url, timeout=10) as response:
                assert response.read() == raw
                assert "mars-rover-42-materials.glb" in response.headers["Content-Disposition"]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("command,ext", [("render", "png"), ("sheet", "png"), ("demo", "gif")])
def test_preview_refuses_overwrite_and_wrong_extension(command, ext, tmp_path):
    old = tmp_path / f"preview.{ext}"
    old.write_bytes(b"keep")
    assert main([command, "-o", str(old)]) == 2
    assert old.read_bytes() == b"keep"
    assert main([command, "--force", "-o", str(old.with_suffix(".glb"))]) == 2
    assert list(tmp_path.iterdir()) == [old]


def test_preview_encoder_error_preserves_file(tmp_path, monkeypatch):
    out = tmp_path / "render.png"
    out.write_bytes(b"original")

    def bad_save(self, buf, **kwargs):
        buf.write(b"partial")
        raise OSError("image writer failed")

    monkeypatch.setattr(Image.Image, "save", bad_save)
    assert main(["render", "--force", "--width", "160", "--height", "120", "-o", str(out)]) == 2
    assert out.read_bytes() == b"original"


def test_demo_centisecond_timing(tmp_path, monkeypatch):
    colors = iter(range(54))

    def draw(*args, **kwargs):
        return Image.new("RGB", (48, 32), (next(colors), 0, 0))

    monkeypatch.setattr(renderer, "render_vehicle", draw)
    out = renderer.render_demo_gif(tmp_path / "turn.gif", fps=24)
    with Image.open(out) as im:
        elapsed = 0
        assert im.n_frames == 54
        for i in range(54):
            im.seek(i)
            elapsed += im.info["duration"]
            assert abs(elapsed - (i + 1) * 1000 / 24) <= 5.001
        assert elapsed == 2250
