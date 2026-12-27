"""Read real export coordinates and interrupt paired writes at the publication boundary."""

import json
import os
import struct
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from mechmesh import export_obj, generate_vehicle
from mechmesh.cli import main
from mechmesh.generator import MeshBuilder
from mechmesh.renderer import render_vehicle
from mechmesh.studio import StudioHandler

ROVER = ["export", "--preset", "mars-rover", "--detail", "0.5"]


def _box(scale=1):
    builder = MeshBuilder()
    builder.add_box((0, 0, 0), (2, 4, 8), 0)
    return builder.build("mars-rover", 42, scale)


def _coordinates(path):
    if path.suffix == ".obj":
        lines = path.read_text().splitlines()
        return np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype="<f4")

    raw = path.read_bytes()
    (size,) = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20 : 20 + size])
    prim = doc["meshes"][0]["primitives"][0]
    pos = doc["accessors"][prim["attributes"]["POSITION"]]
    view = doc["bufferViews"][pos["bufferView"]]
    assert pos["type"] == "VEC3" and pos["componentType"] == 5126
    start = 28 + size + view.get("byteOffset", 0) + pos.get("byteOffset", 0)
    vertices = np.frombuffer(raw, "<f4", pos["count"] * 3, start).reshape(-1, 3)
    np.testing.assert_array_equal(vertices.min(axis=0), pos["min"])
    np.testing.assert_array_equal(vertices.max(axis=0), pos["max"])
    return vertices


@pytest.mark.parametrize("ext", ["glb", "obj"])
@pytest.mark.parametrize("scale", [0.1, 5.0])
def test_cli_scales_every_vertex_and_dimension(tmp_path, ext, scale):
    path = tmp_path / f"model.{ext}"
    assert main([*ROVER, "--scale", str(scale), "-o", str(path)]) == 0
    vertices = _coordinates(path)
    unit = generate_vehicle("mars-rover", detail=0.5)
    np.testing.assert_allclose(vertices, unit.vertices * scale, rtol=2e-6)
    np.testing.assert_allclose(
        np.ptp(vertices, axis=0), np.array(unit.dimensions_m) * scale, rtol=2e-6
    )
    assert vertices[:, 1].min() == 0


def test_small_scale_change_survives_float32_conversion():
    scale = 1.0000005
    expected = np.array([2, 4, 8], dtype=np.float32) * scale
    np.testing.assert_array_equal(_box(scale).dimensions_m, expected)


def test_preview_fits_miniatures_without_resizing_the_mesh():
    miniature = _box(0.001)
    original = miniature.vertices.copy()
    a = render_vehicle(_box(), width=160, height=120, show_hud=False)
    b = render_vehicle(miniature, width=160, height=120, show_hud=False)
    assert np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b))) < 1
    np.testing.assert_array_equal(miniature.vertices, original)
    np.testing.assert_allclose(miniature.dimensions_m, [0.002, 0.004, 0.008])


@pytest.mark.parametrize("scale", ["0", "-1", "nan", "inf", "1e-50", "1e39", "1e38"])
def test_invalid_or_overflowing_factor_preserves_existing_export(tmp_path, scale, capsys):
    path = tmp_path / "model.glb"
    path.write_bytes(b"original")
    assert main([*ROVER, "--scale", scale, "--force", "-o", str(path)]) == 2
    assert "scale" in capsys.readouterr().err
    assert path.read_bytes() == b"original"


def test_studio_rejects_invalid_scale_without_starting_a_download():
    handler = Mock(spec=StudioHandler)
    handler.path = "/api/export.glb?preset=mars-rover&scale=0"
    StudioHandler.do_GET(handler)
    handler._send.assert_called_once()
    status, kind, body = handler._send.call_args.args
    assert status == 400 and kind == "application/json"
    assert "scale" in json.loads(body)["error"]


@pytest.fixture
def pair(tmp_path):
    obj = tmp_path / "pair.obj"
    mtl = obj.with_suffix(".mtl")
    obj.write_text("mtllib pair.mtl\nusemtl Prior\n")
    mtl.write_text("newmtl Prior\n")
    return obj, mtl


def _contents(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
@pytest.mark.parametrize("prior_library", [True, False])
def test_failed_replace_restores_exact_original_pair(
    pair, monkeypatch, after, failure, prior_library
):
    obj, mtl = pair
    if not prior_library:
        mtl.unlink()
    before = _contents(obj.parent)
    replace = os.replace
    injected = False

    def interrupt_once(src, dst):
        nonlocal injected
        if dst == obj and not injected:
            injected = True
            if after:
                replace(src, dst)
            raise failure("interrupted")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupt_once)
    with pytest.raises(failure, match="interrupted"):
        export_obj(_box(), obj, overwrite=True)
    assert _contents(obj.parent) == before


@pytest.mark.parametrize("competitor", [False, True])
def test_exclusive_creation_only_removes_its_own_files(tmp_path, monkeypatch, competitor):
    obj = tmp_path / "pair.obj"
    link = os.link

    def interrupt_link(src, dst):
        if dst == obj and competitor:
            obj.write_bytes(b"someone else's model")
        link(src, dst)
        if dst == obj:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", interrupt_link)
    with pytest.raises(FileExistsError if competitor else KeyboardInterrupt):
        export_obj(_box(), obj, overwrite=False)
    assert _contents(tmp_path) == ({"pair.obj": b"someone else's model"} if competitor else {})


def test_failed_recovery_keeps_previous_materials(pair, monkeypatch):
    obj, mtl = pair
    original = _contents(obj.parent)
    replace = os.replace

    def fail_twice(src, dst):
        if dst == obj or (dst == mtl and src.parent.name == "previous"):
            raise OSError("unavailable")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_twice)
    with pytest.raises(OSError, match="recovery") as failure:
        export_obj(_box(), obj)
    (recovery,) = obj.parent.glob(".mechmesh-*")
    assert str(recovery) in str(failure.value)
    assert (recovery / "previous" / mtl.name).read_bytes() == original[mtl.name]
    assert obj.read_bytes() == original[obj.name]


def test_short_write_never_publishes_either_file(pair, monkeypatch):
    obj, _ = pair
    before = _contents(obj.parent)
    write = Path.write_bytes

    def short_write(path, data):
        return write(path, data[:-1])

    monkeypatch.setattr(Path, "write_bytes", short_write)
    with pytest.raises(OSError, match="Incomplete write"):
        export_obj(_box(), obj)
    assert _contents(obj.parent) == before
