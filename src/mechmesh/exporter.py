"""Valid binary glTF 2.0 (.glb) and Wavefront (.obj/.mtl) exporters for mechmesh."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .generator import MATERIALS, MeshData


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0,1] vertex colors to linear RGB required by glTF 2.0 COLOR_0."""
    c = np.clip(srgb.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _validate(mesh: MeshData) -> None:
    """Check the shared geometry contract before conversion to binary or text."""
    if any(char in str(mesh.preset) + str(mesh.seed) for char in "\r\n\0"):
        raise ValueError("invalid mesh label")
    v, f = mesh.vertices, mesh.faces
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("vertices must be a nonempty finite Nx3 array")
    if np.abs(v).max() > np.finfo(np.float32).max:
        raise ValueError("vertices exceed float32 range")
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces must contain valid integer triangle indices")
    a, b, c = v.astype(np.float32).astype(np.float64)[f].transpose(1, 0, 2)
    if np.any(np.all(np.cross(b - a, c - a) == 0, axis=1)):
        raise ValueError("degenerate triangle after float32 conversion")
    if mesh.normals.shape != v.shape or not np.allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-4):
        raise ValueError("expected one unit normal per vertex")
    for values, shape in ((mesh.colors, v.shape), (mesh.emissive, (len(v),))):
        if values.shape != shape or not ((values >= 0) & (values <= 1)).all():
            raise ValueError("colors and emissive values must be in [0, 1] for each vertex")
    ids = mesh.material_ids
    if ids.shape != (len(f),) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(MATERIALS):
        raise ValueError("expected a valid material id for each triangle")


def _rollback_files(staged: dict[Path, Path], backups: dict[Path, Path], overwrite: bool) -> list[Path]:
    """Undo only completed publications, including a syscall interrupted on return."""
    failed = []
    for path, temp in reversed(staged.items()):
        try:
            if overwrite:
                # A successful rename consumes its source, even when Ctrl-C
                # arrives before Python can record that the rename succeeded.
                if temp.exists():
                    continue
            elif path.is_symlink() or not path.exists() or not temp.samefile(path):
                # Another writer may have won the no-clobber create.
                continue
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink(missing_ok=True)
        except (OSError, KeyboardInterrupt):
            failed.append(path)
    return failed


def _write_files(files: dict[Path, bytes], overwrite: bool) -> None:
    """Stage siblings and keep recovery copies if rollback itself fails."""
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")
    parent = next(iter(files)).parent
    parent.mkdir(parents=True, exist_ok=True)
    for path in files:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"expected a regular output file at {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists, use --force to replace it")

    staged = {}
    backups = {}
    keep = False
    folder = Path(tempfile.mkdtemp(prefix=".mechmesh-", dir=parent))
    try:
        for index, (path, data) in enumerate(files.items()):
            temp = folder / f"new-{index}"
            if not data or temp.write_bytes(data) != len(data) or temp.stat().st_size != len(data):
                raise OSError(f"Incomplete write for {path.name}")
            staged[path] = temp
            if overwrite and path.exists():
                backup = folder / "previous" / path.name
                backup.parent.mkdir(exist_ok=True)
                shutil.copy2(path, backup)
                previous = path.stat()
                if backup.stat().st_size != previous.st_size:
                    raise OSError(f"Incomplete backup for {path.name}")
                temp.chmod(previous.st_mode & 0o777)
                backups[path] = backup

        try:
            for path, temp in staged.items():
                if overwrite:
                    os.replace(temp, path)
                else:
                    os.link(temp, path)
        except BaseException as exc:
            keep = True
            failed = _rollback_files(staged, backups, overwrite)
            if failed:
                names = ", ".join(path.name for path in failed)
                raise OSError(f"Could not restore {names}. Check recovery files in {folder}") from exc
            keep = False
            raise
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)


def mesh_to_glb_bytes(mesh: MeshData, *, split_materials: bool = False) -> bytes:
    """Serialize a GLB with a shared material or editable material primitives."""
    _validate(mesh)
    primitives = []
    materials = []
    views = []
    accessors = []
    binary = bytearray()

    def attribute(values: np.ndarray, *, bounds: bool = False) -> int:
        """Append an aligned vector stream or scalar triangle indices."""
        indices = values.ndim == 1
        data = np.ascontiguousarray(values)
        view = {
            "buffer": 0,
            "byteOffset": len(binary),
            "byteLength": data.nbytes,
            "target": 34963 if indices else 34962,
        }
        accessor = {
            "bufferView": len(views),
            "componentType": (5123 if data.itemsize == 2 else 5125) if indices else 5126,
            "count": len(data),
            "type": "SCALAR" if indices else "VEC3",
        }
        if bounds:
            accessor["min"] = data.min(axis=0).tolist()
            accessor["max"] = data.max(axis=0).tolist()
        binary.extend(_pad4(data.tobytes(), b"\x00"))
        views.append(view)
        accessors.append(accessor)
        return len(accessors) - 1

    groups = np.unique(mesh.material_ids) if split_materials else [None]
    for mid in groups:
        if mid is None:
            # Preserve the original single-primitive stream and baked highlights.
            vertices = slice(None)
            indices = mesh.faces.ravel().astype("<u4", copy=False)
            colors = np.clip(mesh.colors + mesh.emissive[:, None] * 0.22, 0.0, 1.0)
            name = "mechmesh_aerospace_pbr"
        else:
            # Compact each primitive, retaining the original winding, hard
            # edges and colors, even for faces sharing a vertex across groups.
            faces = mesh.faces[mesh.material_ids == mid].ravel()
            vertices, inverse = np.unique(faces, return_inverse=True)
            # glTF reserves the maximum index for primitive restart.
            indices = inverse.astype("<u2" if len(vertices) <= 65535 else "<u4")
            colors = mesh.colors[vertices]
            name = MATERIALS[int(mid)][0]
        linear = _srgb_to_linear(colors).astype("<f4", copy=False)
        material = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.42,
                "roughnessFactor": 0.40,
            },
        }
        if mid is not None:
            # glTF has one emissive factor per material. Preserve the vertex
            # color attribute separately from the mean emitted linear color.
            emission = np.mean(linear * mesh.emissive[vertices, None], axis=0, dtype=np.float64)
            if emission.any():
                material["emissiveFactor"] = emission.tolist()
        primitives.append({
            "attributes": {
                "POSITION": attribute(mesh.vertices[vertices].astype("<f4", copy=False), bounds=True),
                "NORMAL": attribute(mesh.normals[vertices].astype("<f4", copy=False)),
                "COLOR_0": attribute(linear),
            },
            "indices": attribute(indices),
            "material": len(materials),
            "mode": 4,
        })
        materials.append(material)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "mechmesh 1.0.0",
            "copyright": "MIT License - Commercial Use Permitted",
        },
        "scene": 0,
        "scenes": [{"name": mesh.preset, "nodes": [0]}],
        "nodes": [{"name": f"{mesh.preset}_seed_{mesh.seed}", "mesh": 0}],
        "materials": materials,
        "meshes": [{"name": mesh.preset, "primitives": primitives}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    json_bytes = _pad4(json.dumps(gltf, allow_nan=False, separators=(",", ":")).encode("utf-8"), b" ")
    total_length = 12 + 8 + len(json_bytes) + 8 + len(binary)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    chunk_json = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk_bin = struct.pack("<II", len(binary), 0x004E4942) + binary
    return header + chunk_json + chunk_bin


def export_glb(mesh: MeshData, path: str | Path, *, overwrite: bool = True,
               split_materials: bool = False) -> Path:
    """Write MeshData to a binary glTF 2.0 (.glb) file."""
    out = Path(path)
    if out.suffix.lower() != ".glb":
        raise ValueError("binary glTF output must end in .glb")
    _write_files({out: mesh_to_glb_bytes(mesh, split_materials=split_materials)}, overwrite)
    return out


def mesh_to_obj_mtl(mesh: MeshData, mtl_filename: str = "model.mtl") -> tuple[str, str]:
    """Serialize MeshData into Wavefront .obj and companion .mtl text."""
    _validate(mesh)
    if (not mtl_filename.lower().endswith(".mtl")
            or any(ch.isspace() or ch in "/\\#:\0" for ch in mtl_filename)):
        raise ValueError("use a sibling .mtl filename without spaces, # or path separators")
    obj_lines = [
        f"# mechmesh 1.0.0 - {mesh.preset} (seed={mesh.seed})",
        f"# vertices={mesh.vertex_count} faces={mesh.face_count} parts={mesh.part_count}",
        "# units=m up=Y coordinates=right-handed",
        f"mtllib {mtl_filename}",
        f"o {mesh.preset}",
    ]

    v = mesh.vertices
    c = mesh.colors
    n = mesh.normals
    for i in range(mesh.vertex_count):
        obj_lines.append(
            f"v {v[i, 0]:.9g} {v[i, 1]:.9g} {v[i, 2]:.9g} {c[i, 0]:.4f} {c[i, 1]:.4f} {c[i, 2]:.4f}"
        )
    for i in range(mesh.vertex_count):
        obj_lines.append(f"vn {n[i, 0]:.9g} {n[i, 1]:.9g} {n[i, 2]:.9g}")

    # Group faces by material_id for clean multi-material import
    used_mats = np.unique(mesh.material_ids)
    for mid in used_mats:
        mat_name = MATERIALS[int(mid)][0]
        obj_lines.append(f"g {mesh.preset}_{mat_name}")
        obj_lines.append(f"usemtl {mat_name}")
        mask = np.nonzero(mesh.material_ids == mid)[0]
        for fi in mask:
            a, b, d = int(mesh.faces[fi, 0]) + 1, int(mesh.faces[fi, 1]) + 1, int(mesh.faces[fi, 2]) + 1
            obj_lines.append(f"f {a}//{a} {b}//{b} {d}//{d}")

    mtl_lines = [f"# mechmesh 1.0.0 material library for {mesh.preset}"]
    for name, kd, ks, ns, ke_s in MATERIALS:
        ke = (kd[0] * ke_s, kd[1] * ke_s, kd[2] * ke_s)
        mtl_lines.extend(
            [
                f"newmtl {name}",
                f"Ka {kd[0] * 0.15:.4f} {kd[1] * 0.15:.4f} {kd[2] * 0.15:.4f}",
                f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}",
                f"Ks {ks[0]:.4f} {ks[1]:.4f} {ks[2]:.4f}",
                f"Ke {ke[0]:.4f} {ke[1]:.4f} {ke[2]:.4f}",
                f"Ns {ns:.1f}",
                "d 1.0",
                "illum 2",
                "",
            ]
        )

    return "\n".join(obj_lines) + "\n", "\n".join(mtl_lines)


def export_obj(mesh: MeshData, path: str | Path, *, overwrite: bool = True) -> tuple[Path, Path]:
    """Write a matching Wavefront .obj and .mtl pair after validating both paths."""
    obj = Path(path)
    if obj.suffix.lower() != ".obj":
        raise ValueError("Wavefront output must end in .obj")
    mtl = obj.with_suffix(".mtl")
    model, library = mesh_to_obj_mtl(mesh, mtl.name)
    _write_files({mtl: library.encode(), obj: model.encode()}, overwrite)
    return obj, mtl


def mesh_to_obj_zip(mesh: MeshData) -> bytes:
    """Return a deterministic archive with two sibling Wavefront files."""
    stem = f"{mesh.preset}-{mesh.seed}"
    model, library = mesh_to_obj_mtl(mesh, stem + ".mtl")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for ext, content in ((".obj", model), (".mtl", library)):
            archive.writestr(zipfile.ZipInfo(stem + ext), content, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()
