"""Round-trip invariants for model files and Studio downloads."""

import io
import os
import shutil
import subprocess
import threading
import urllib.request
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mechmesh import PRESETS, export_glb, export_obj, generate_vehicle, mesh_to_obj_zip
from mechmesh.cli import main
from mechmesh.generator import MeshBuilder
from mechmesh.studio import _studio_html, create_server


def test_torus_outward_winding_and_normals():
    builder = MeshBuilder()
    builder.add_torus((0, 0, 0), 5, 1, 24, 12, 0)
    mesh = builder.build("torus", 1, 1)
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    assert np.sum(a * np.cross(b, c)) / 6 == pytest.approx(93.175, abs=0.001)
    points = mesh.vertices - [0, 1, 0]
    radial = points * [1, 0, 1]
    nearest = radial * (5 / np.linalg.norm(radial, axis=1, keepdims=True))
    assert np.min(np.sum(mesh.normals * (points - nearest), axis=1)) > 0.98


@pytest.mark.parametrize("hemisphere, rim_edges", [(False, 0), (True, 12)])
def test_sphere_poles_are_closed(hemisphere, rim_edges):
    builder = MeshBuilder()
    builder.add_sphere((0, 0, 0), 2, 8, 12, 0, hemisphere=hemisphere)
    mesh = builder.build("sphere", 1, 1)
    edges = Counter(tuple(sorted((face[i], face[i - 1]))) for face in mesh.faces for i in range(3))
    assert max(edges.values()) == 2
    assert sum(v == 1 for v in edges.values()) == rim_edges


def test_partial_lathe_orientation():
    builder = MeshBuilder()
    builder.add_lathe([(1, 0), (1, 2)], 12, 1, smooth=False, phi_end=np.pi)
    mesh = builder.build("lathe", 1, 1)
    # Recentering shifts Z by half the depth.
    assert np.all(np.sum((mesh.vertices + [0, 0, mesh.dimensions_m[2] / 2]) * mesh.normals, axis=1) > 0)


@pytest.mark.parametrize("preset", PRESETS)
def test_material_libraries_and_vertex_precision(preset, tmp_path):
    mesh = generate_vehicle(preset, detail=0.5, scale=0.25)
    obj, mtl = export_obj(mesh, tmp_path / "model.obj")
    lines = obj.read_text().splitlines()
    assert f"mtllib {mtl.name}" in lines
    declared = {line.split()[1] for line in mtl.read_text().splitlines() if line.startswith("newmtl ")}
    used = {line.split()[1] for line in lines if line.startswith("usemtl ")}
    assert used <= declared and len(used) == len(np.unique(mesh.material_ids))
    verts = np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype="f4")
    assert np.array_equal(verts, mesh.vertices)


@pytest.fixture
def mesh():
    return generate_vehicle("mars-rover", detail=0.5)


@pytest.mark.parametrize("bad", ["glb", "mtl", "obj"])
def test_invalid_mesh_preserves_output(mesh, tmp_path, bad):
    dest = tmp_path / ("model.glb" if bad == "glb" else "model.obj")
    dest.write_bytes(b"keep")
    if bad == "glb":
        mesh.vertices[0, 0] = np.nan
    elif bad == "mtl":
        mesh.material_ids[0] = 250
    else:
        mesh.faces[0, 1] = mesh.vertex_count
    with pytest.raises(ValueError):
        (export_glb if bad == "glb" else export_obj)(mesh, dest)
    assert dest.read_bytes() == b"keep"


def test_quantized_degeneracy(mesh, tmp_path):
    vertices = mesh.vertices.astype(float)
    i, j, _ = mesh.faces[0]
    vertices[i] = np.nextafter(vertices[j], 0)
    with pytest.raises(ValueError, match="degenerate"):
        export_glb(replace(mesh, vertices=vertices), tmp_path / "bad.glb")


def test_rollback_on_second_replace(mesh, tmp_path, monkeypatch):
    obj = tmp_path / "test.obj"
    mtl = obj.with_suffix(".mtl")
    obj.write_bytes(b"old model")
    mtl.write_bytes(b"old library")
    original = os.replace

    def fail_second(src, dest):
        if dest == obj:
            raise OSError("interrupted")
        original(src, dest)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="interrupted"):
        export_obj(mesh, obj)
    assert (obj.read_bytes(), mtl.read_bytes()) == (b"old model", b"old library")
    assert set(tmp_path.iterdir()) == {obj, mtl}


def test_cli_format_inference_and_protection(tmp_path):
    out = tmp_path / "rover.obj"
    params = ["export", "--preset", "mars-rover", "-o", str(out)]
    mtl = out.with_suffix(".mtl")
    mtl.write_bytes(b"hand edited")
    assert main(params) == 2
    assert not out.exists() and mtl.read_bytes() == b"hand edited"
    assert main([*params, "--force", "--format", "glb"]) == 2
    assert main([*params, "--force"]) == 0
    assert "mtllib rover.mtl" in out.read_text()
    assert "newmtl " in mtl.read_text()


@pytest.mark.parametrize("key", ["scale", "span", "detail"])
def test_nonfinite_inputs(key):
    with pytest.raises(ValueError, match="finite"):
        generate_vehicle(**{key: float("nan")})


@pytest.mark.skipif(not shutil.which("node"), reason="Node is optional")
def test_studio_javascript_parses():
    script = _studio_html().split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "--check"], input=script, text=True, check=True)


def test_studio_download_contains_both_files(mesh):
    server = create_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def fetch(ext):
            url = f"http://127.0.0.1:{server.server_port}/api/export.{ext}?preset=mars-rover&detail=0.5"
            with urllib.request.urlopen(url, timeout=10) as response:
                return response.read()

        archive = fetch("zip")
        assert archive == mesh_to_obj_zip(mesh)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            assert z.namelist() == ["mars-rover-42.obj", "mars-rover-42.mtl"]
            for member in z.namelist():
                assert z.read(member) == fetch(Path(member).suffix[1:])
            assert b"mtllib mars-rover-42.mtl" in z.read(z.namelist()[0])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
