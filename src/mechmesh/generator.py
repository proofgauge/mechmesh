"""Pure-Python + NumPy procedural hard-surface 3D aerospace mesh generator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .presets import get_preset

# Declarative aerospace material palette: (name, diffuse_rgb, specular_rgb, shininess, emissive_strength)
MATERIALS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float, float], ...] = (
    ("steel", (0.78, 0.82, 0.87), (0.85, 0.88, 0.92), 96.0, 0.0),
    ("titanium", (0.86, 0.88, 0.91), (0.65, 0.68, 0.72), 64.0, 0.0),
    ("ceramic_black", (0.14, 0.16, 0.20), (0.28, 0.30, 0.34), 32.0, 0.0),
    ("carbon_slate", (0.23, 0.27, 0.33), (0.45, 0.48, 0.54), 52.0, 0.0),
    ("gold_foil", (0.88, 0.69, 0.24), (0.95, 0.82, 0.42), 110.0, 0.0),
    ("solar_blue", (0.12, 0.27, 0.60), (0.55, 0.68, 0.90), 88.0, 0.0),
    ("truss_grey", (0.46, 0.50, 0.56), (0.55, 0.58, 0.64), 48.0, 0.0),
    ("glow_cyan", (0.25, 0.90, 1.00), (0.80, 0.95, 1.00), 120.0, 0.95),
    ("glow_radiator", (1.00, 0.36, 0.14), (1.00, 0.65, 0.35), 40.0, 0.92),
    ("glow_amber", (1.00, 0.78, 0.32), (1.00, 0.90, 0.65), 80.0, 0.85),
    ("regolith", (0.34, 0.36, 0.40), (0.12, 0.12, 0.14), 10.0, 0.0),
)

MAT_STEEL = 0
MAT_TITANIUM = 1
MAT_CERAMIC = 2
MAT_CARBON = 3
MAT_GOLD = 4
MAT_SOLAR = 5
MAT_TRUSS = 6
MAT_GLOW_CYAN = 7
MAT_GLOW_RAD = 8
MAT_GLOW_AMBER = 9
MAT_REGOLITH = 10


@dataclass
class MeshData:
    """Hard-surface 3D triangle mesh with per-vertex normals, sRGB colors, emissive mask, and material IDs."""

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (M, 3) uint32
    normals: np.ndarray  # (N, 3) float32
    colors: np.ndarray  # (N, 3) float32 in [0, 1] sRGB
    emissive: np.ndarray  # (N,) float32 in [0, 1]
    material_ids: np.ndarray  # (M,) uint8
    part_count: int
    preset: str
    seed: int
    dimensions_m: tuple[float, float, float]

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])


def _rot_matrix(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _basis_from_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm < 1e-9:
        return (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        )
    y_dir = a / norm
    up = np.array([0.0, 1.0, 0.0]) if abs(y_dir[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    x_dir = np.cross(up, y_dir)
    x_dir /= max(float(np.linalg.norm(x_dir)), 1e-9)
    z_dir = np.cross(x_dir, y_dir)
    z_dir /= max(float(np.linalg.norm(z_dir)), 1e-9)
    return x_dir, y_dir, z_dir


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    acc = np.zeros_like(verts, dtype=np.float64)
    np.add.at(acc, faces[:, 0], fn)
    np.add.at(acc, faces[:, 1], fn)
    np.add.at(acc, faces[:, 2], fn)
    lens = np.linalg.norm(acc, axis=1, keepdims=True)
    lens = np.where(lens < 1e-9, 1.0, lens)
    return (acc / lens).astype(np.float32)


def _split_flat(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    emissive: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split vertices per triangle for razor-sharp hard-surface flat normals."""
    fv = verts[faces]  # (M, 3, 3)
    fn = np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0])
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    lens = np.where(lens < 1e-9, 1.0, lens)
    fn = fn / lens
    m = faces.shape[0]
    out_v = fv.reshape(-1, 3).astype(np.float32)
    out_n = np.repeat(fn, 3, axis=0).astype(np.float32)
    out_c = colors[faces].reshape(-1, 3).astype(np.float32)
    out_e = emissive[faces].reshape(-1).astype(np.float32)
    out_f = np.arange(m * 3, dtype=np.uint32).reshape(m, 3)
    return out_v, out_f, out_n, out_c, out_e


def _scale_factor(scale: float) -> float:
    limits = np.finfo(np.float32)
    if isinstance(scale, (bool, np.bool_)) or not float(limits.tiny) <= scale <= float(limits.max):
        raise ValueError("scale must be positive, finite and within the normal float32 range")
    return float(scale)


class MeshBuilder:
    """Accumulates procedural hard-surface 3D parts into a unified MeshData."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._normals: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._emissive: list[np.ndarray] = []
        self._mat_ids: list[np.ndarray] = []
        self._v_offset = 0
        self.part_count = 0

    def add_raw(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        color: tuple[float, float, float] | np.ndarray,
        mat_id: int,
        *,
        smooth: bool = False,
        emissive: float | np.ndarray = 0.0,
        orient_center: np.ndarray | None = None,
    ) -> None:
        if len(faces) == 0 or len(verts) == 0:
            return
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.uint32).copy()

        # Optional outward winding guarantee relative to a reference center
        if orient_center is not None:
            c = np.asarray(orient_center, dtype=np.float64)
            v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            tri_c = (v0 + v1 + v2) / 3.0
            dot = np.sum(fn * (tri_c - c), axis=1)
            flip = dot < 0.0
            if np.any(flip):
                f[flip, 1], f[flip, 2] = f[flip, 2].copy(), f[flip, 1].copy()

        n_verts = v.shape[0]
        if isinstance(color, np.ndarray) and color.ndim == 2:
            col = np.clip(color.astype(np.float32), 0.0, 1.0)
        else:
            col = np.tile(np.asarray(color, dtype=np.float32), (n_verts, 1))

        if isinstance(emissive, np.ndarray):
            em = np.clip(emissive.astype(np.float32), 0.0, 1.0)
        else:
            em = np.full(n_verts, float(emissive), dtype=np.float32)

        if smooth:
            out_v = v.astype(np.float32)
            out_f = f
            out_n = _compute_smooth_normals(v, f)
            out_c = col
            out_e = em
        else:
            out_v, out_f, out_n, out_c, out_e = _split_flat(v, f, col, em)

        self._verts.append(out_v)
        self._faces.append(out_f + np.uint32(self._v_offset))
        self._normals.append(out_n)
        self._colors.append(out_c)
        self._emissive.append(out_e)
        self._mat_ids.append(np.full(out_f.shape[0], mat_id, dtype=np.uint8))
        self._v_offset += out_v.shape[0]
        self.part_count += 1

    def add_box(
        self,
        center: tuple[float, float, float] | np.ndarray,
        size: tuple[float, float, float],
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        emissive: float | None = None,
        subdiv: tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        sx, sy, sz = size
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        nx, ny, nz = max(1, subdiv[0]), max(1, subdiv[1]), max(1, subdiv[2])

        verts_list: list[np.ndarray] = []
        faces_list: list[np.ndarray] = []
        offset = 0

        def add_quad_grid(
            origin: np.ndarray,
            u_vec: np.ndarray,
            v_vec: np.ndarray,
            nu: int,
            nv: int,
        ) -> None:
            nonlocal offset
            us = np.linspace(0.0, 1.0, nu + 1)
            vs = np.linspace(0.0, 1.0, nv + 1)
            uu, vv = np.meshgrid(us, vs, indexing="ij")
            pts = (
                origin[None, :]
                + uu.ravel()[:, None] * u_vec[None, :]
                + vv.ravel()[:, None] * v_vec[None, :]
            )
            verts_list.append(pts)
            fs = []
            for i in range(nu):
                for j in range(nv):
                    a = offset + i * (nv + 1) + j
                    b = a + (nv + 1)
                    c = b + 1
                    d = a + 1
                    fs.append([a, b, c])
                    fs.append([a, c, d])
            faces_list.append(np.asarray(fs, dtype=np.uint32))
            offset += pts.shape[0]

        # 6 faces
        add_quad_grid(np.array([-hx, -hy, hz]), np.array([sx, 0, 0]), np.array([0, sy, 0]), nx, ny)
        add_quad_grid(np.array([hx, -hy, -hz]), np.array([-sx, 0, 0]), np.array([0, sy, 0]), nx, ny)
        add_quad_grid(np.array([hx, -hy, hz]), np.array([0, 0, -sz]), np.array([0, sy, 0]), nz, ny)
        add_quad_grid(np.array([-hx, -hy, -hz]), np.array([0, 0, sz]), np.array([0, sy, 0]), nz, ny)
        add_quad_grid(np.array([-hx, hy, hz]), np.array([sx, 0, 0]), np.array([0, 0, -sz]), nx, nz)
        add_quad_grid(np.array([-hx, -hy, -hz]), np.array([sx, 0, 0]), np.array([0, 0, sz]), nx, nz)

        v = np.vstack(verts_list)
        f = np.vstack(faces_list)
        if rot != (0.0, 0.0, 0.0):
            v = v @ _rot_matrix(*rot).T
        c_arr = np.asarray(center, dtype=np.float64)
        v = v + c_arr
        col = color if color is not None else MATERIALS[mat_id][1]
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        self.add_raw(v, f, col, mat_id, smooth=False, emissive=em, orient_center=c_arr)

    def add_frustum(
        self,
        p0: tuple[float, float, float] | np.ndarray,
        p1: tuple[float, float, float] | np.ndarray,
        r0: float,
        r1: float,
        segs: int,
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        cap0: bool = True,
        cap1: bool = True,
        smooth: bool = True,
        emissive: float | None = None,
        rings: int = 1,
    ) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        axis = b - a
        length = float(np.linalg.norm(axis))
        if length < 1e-6:
            return
        x_dir, y_dir, z_dir = _basis_from_axis(axis)
        segs = max(5, int(segs))
        rings = max(1, int(rings))
        angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)

        ring_pts = []
        for k in range(rings + 1):
            t = k / rings
            pos = a + axis * t
            rad = r0 * (1.0 - t) + r1 * t
            pts = pos[None, :] + rad * (ca[:, None] * x_dir[None, :] + sa[:, None] * z_dir[None, :])
            ring_pts.append(pts)
        verts = np.vstack(ring_pts)
        faces = []
        for k in range(rings):
            base = k * segs
            nxt = (k + 1) * segs
            for i in range(segs):
                ni = (i + 1) % segs
                faces.append([base + i, base + ni, nxt + ni])
                faces.append([base + i, nxt + ni, nxt + i])

        col = color if color is not None else MATERIALS[mat_id][1]
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        mid = 0.5 * (a + b)
        self.add_raw(verts, np.asarray(faces, dtype=np.uint32), col, mat_id, smooth=smooth, emissive=em, orient_center=mid)

        # Flat caps for crisp cylinder ends
        if cap0 and r0 > 1e-5:
            cv = np.vstack([a[None, :], ring_pts[0]])
            cf = [[0, 1 + (i + 1) % segs, 1 + i] for i in range(segs)]
            self.add_raw(cv, np.asarray(cf, dtype=np.uint32), col, mat_id, smooth=False, emissive=em, orient_center=mid)
        if cap1 and r1 > 1e-5:
            cv = np.vstack([b[None, :], ring_pts[-1]])
            cf = [[0, 1 + i, 1 + (i + 1) % segs] for i in range(segs)]
            self.add_raw(cv, np.asarray(cf, dtype=np.uint32), col, mat_id, smooth=False, emissive=em, orient_center=mid)

    def add_lathe(
        self,
        profile_ry: list[tuple[float, float]],
        segs: int,
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        smooth: bool = True,
        emissive: float | None = None,
        phi_start: float = 0.0,
        phi_end: float = 2.0 * math.pi,
        cap_bottom: bool = False,
        cap_top: bool = False,
    ) -> None:
        """Surface of revolution around local Y axis from (radius, y) profile points."""
        segs = max(6, int(segs))
        full = abs((phi_end - phi_start) - 2.0 * math.pi) < 1e-4
        angles = np.linspace(phi_start, phi_end, segs, endpoint=not full)
        n_ang = len(angles)
        ca, sa = np.cos(angles), np.sin(angles)

        rings = []
        for r, y in profile_ry:
            pts = np.stack([r * ca, np.full(n_ang, y), r * sa], axis=1)
            rings.append(pts)
        verts = np.vstack(rings)
        faces = []
        n_rings = len(profile_ry)
        step_limit = n_ang if full else n_ang - 1
        for k in range(n_rings - 1):
            b0 = k * n_ang
            b1 = (k + 1) * n_ang
            for i in range(step_limit):
                ni = (i + 1) % n_ang
                faces.append([b0 + i, b0 + ni, b1 + ni])
                faces.append([b0 + i, b1 + ni, b1 + i])

        rm = _rot_matrix(*rot)
        c_arr = np.asarray(center, dtype=np.float64)
        verts_w = verts @ rm.T + c_arr
        y_mid = 0.5 * (profile_ry[0][1] + profile_ry[-1][1])
        ref_center = np.array([0.0, y_mid, 0.0]) @ rm.T + c_arr

        col = color if color is not None else MATERIALS[mat_id][1]
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        self.add_raw(
            verts_w,
            np.asarray(faces, dtype=np.uint32),
            col,
            mat_id,
            smooth=smooth,
            emissive=em,
            orient_center=ref_center,
        )

        if full and cap_bottom and profile_ry[0][0] > 1e-5:
            b_pt = np.array([[0.0, profile_ry[0][1], 0.0]]) @ rm.T + c_arr
            cv = np.vstack([b_pt, rings[0] @ rm.T + c_arr])
            cf = [[0, 1 + (i + 1) % n_ang, 1 + i] for i in range(n_ang)]
            self.add_raw(cv, np.asarray(cf, dtype=np.uint32), col, mat_id, smooth=False, emissive=em, orient_center=ref_center)
        if full and cap_top and profile_ry[-1][0] > 1e-5:
            t_pt = np.array([[0.0, profile_ry[-1][1], 0.0]]) @ rm.T + c_arr
            cv = np.vstack([t_pt, rings[-1] @ rm.T + c_arr])
            cf = [[0, 1 + i, 1 + (i + 1) % n_ang] for i in range(n_ang)]
            self.add_raw(cv, np.asarray(cf, dtype=np.uint32), col, mat_id, smooth=False, emissive=em, orient_center=ref_center)

    def add_torus(
        self,
        center: tuple[float, float, float],
        major_r: float,
        minor_r: float,
        major_segs: int,
        minor_segs: int,
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        smooth: bool = True,
        emissive: float | None = None,
    ) -> None:
        major_segs = max(12, int(major_segs))
        minor_segs = max(6, int(minor_segs))
        u = np.linspace(0.0, 2.0 * math.pi, major_segs, endpoint=False)
        v = np.linspace(0.0, 2.0 * math.pi, minor_segs, endpoint=False)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        x = (major_r + minor_r * np.cos(vv)) * np.cos(uu)
        y = minor_r * np.sin(vv)
        z = (major_r + minor_r * np.cos(vv)) * np.sin(uu)
        verts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        faces = []
        for i in range(major_segs):
            ni = (i + 1) % major_segs
            for j in range(minor_segs):
                nj = (j + 1) % minor_segs
                a = i * minor_segs + j
                b = ni * minor_segs + j
                c = ni * minor_segs + nj
                d = i * minor_segs + nj
                # The outward orientation follows the minor tangent crossed
                # with the major tangent, including on the inside of the ring.
                faces.append([a, c, b])
                faces.append([a, d, c])
        rm = _rot_matrix(*rot)
        c_arr = np.asarray(center, dtype=np.float64)
        verts_w = verts @ rm.T + c_arr
        col = color if color is not None else MATERIALS[mat_id][1]
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        self.add_raw(verts_w, np.asarray(faces, dtype=np.uint32), col, mat_id, smooth=smooth, emissive=em)

    def add_sphere(
        self,
        center: tuple[float, float, float],
        radius: float,
        lat_segs: int,
        lon_segs: int,
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        smooth: bool = True,
        emissive: float | None = None,
        hemisphere: bool = False,
        scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        lat_segs = max(4, int(lat_segs))
        lon_segs = max(8, int(lon_segs))
        t_min = 0.0 if hemisphere else -0.5 * math.pi
        lats = np.linspace(t_min, 0.5 * math.pi, lat_segs + 1)
        # A shared pole and a fan of triangles close each end. The
        # hemisphere keeps its intentional equatorial opening.
        angles = np.linspace(0.0, 2.0 * math.pi, lon_segs, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        bands = lats[:-1] if hemisphere else lats[1:-1]
        rings = [
            np.stack([math.cos(a) * ca, np.full(lon_segs, math.sin(a)), math.cos(a) * sa], axis=1)
            for a in bands
        ]
        top = len(rings) * lon_segs
        poles = [[0, 1, 0]] if hemisphere else [[0, 1, 0], [0, -1, 0]]
        verts = np.vstack([*rings, poles]) * radius * np.asarray(scale_xyz)
        faces = []
        for i in range(lon_segs):
            ni = (i + 1) % lon_segs
            faces.append([top - lon_segs + i, top - lon_segs + ni, top])
            if not hemisphere:
                faces.append([i, top + 1, ni])
            for k in range(len(rings) - 1):
                b0, b1 = k * lon_segs, (k + 1) * lon_segs
                faces.append([b0 + i, b0 + ni, b1 + ni])
                faces.append([b0 + i, b1 + ni, b1 + i])
        c_arr = np.asarray(center, dtype=np.float64)
        verts_w = verts + c_arr
        col = color if color is not None else MATERIALS[mat_id][1]
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        self.add_raw(verts_w, np.asarray(faces, dtype=np.uint32), col, mat_id, smooth=smooth, emissive=em, orient_center=c_arr)

    def add_wing(
        self,
        origin: tuple[float, float, float],
        span: float,
        root_chord: float,
        tip_chord: float,
        thickness: float,
        mat_id: int,
        color: tuple[float, float, float] | None = None,
        *,
        sweep_z: float = 0.0,
        dihedral_y: float = 0.0,
        side: int = 1,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        emissive: float | None = None,
        span_segs: int = 4,
        tip_color: tuple[float, float, float] | None = None,
    ) -> None:
        """Swept trapezoidal airfoil/fin extending along +X (side=1) or -X (side=-1)."""
        span_segs = max(2, int(span_segs))
        # Diamond-beveled hard-surface airfoil cross-section (4 vertices per station)
        station_verts = []
        station_cols = []
        base_col = np.asarray(color if color is not None else MATERIALS[mat_id][1], dtype=np.float32)
        end_col = np.asarray(tip_color, dtype=np.float32) if tip_color is not None else base_col

        for k in range(span_segs + 1):
            t = k / span_segs
            x = side * span * t
            y = dihedral_y * t
            z_off = sweep_z * t
            chord = root_chord * (1.0 - t) + tip_chord * t
            th = thickness * (1.0 - 0.55 * t)
            # Leading edge, top ridge, trailing edge, bottom ridge
            pts = np.array(
                [
                    [x, y, z_off + 0.5 * chord],
                    [x, y + 0.5 * th, z_off + 0.08 * chord],
                    [x, y, z_off - 0.5 * chord],
                    [x, y - 0.5 * th, z_off + 0.08 * chord],
                ],
                dtype=np.float64,
            )
            station_verts.append(pts)
            col_t = base_col * (1.0 - t) + end_col * t
            station_cols.append(np.tile(col_t, (4, 1)))

        verts = np.vstack(station_verts)
        cols = np.vstack(station_cols)
        faces = []
        for k in range(span_segs):
            b0, b1 = k * 4, (k + 1) * 4
            for i in range(4):
                ni = (i + 1) % 4
                faces.append([b0 + i, b0 + ni, b1 + ni])
                faces.append([b0 + i, b1 + ni, b1 + i])
        # Root & tip caps
        faces.extend([[0, 2, 1], [0, 3, 2]])
        last = span_segs * 4
        faces.extend([[last, last + 1, last + 2], [last, last + 2, last + 3]])

        rm = _rot_matrix(*rot)
        o_arr = np.asarray(origin, dtype=np.float64)
        verts_w = verts @ rm.T + o_arr
        ref_center = np.mean(verts_w, axis=0)
        em = emissive if emissive is not None else MATERIALS[mat_id][4]
        self.add_raw(verts_w, np.asarray(faces, dtype=np.uint32), cols, mat_id, smooth=False, emissive=em, orient_center=ref_center)

    def add_wheel(
        self,
        center: tuple[float, float, float],
        radius: float,
        width: float,
        segs: int = 16,
    ) -> None:
        cx, cy, cz = center
        hw = width * 0.5
        # Tire drum along X axis
        self.add_frustum((cx - hw, cy, cz), (cx + hw, cy, cz), radius, radius, segs, MAT_CERAMIC, smooth=True)
        # Metallic inner hubcap
        self.add_frustum(
            (cx - hw * 1.08, cy, cz),
            (cx + hw * 1.08, cy, cz),
            radius * 0.52,
            radius * 0.52,
            max(8, segs // 2),
            MAT_STEEL,
            smooth=False,
        )
        # Tread cleats around circumference
        n_cleats = max(8, segs // 2)
        for i in range(n_cleats):
            ang = (2.0 * math.pi * i) / n_cleats
            ry = cy + math.sin(ang) * (radius * 1.02)
            rz = cz + math.cos(ang) * (radius * 1.02)
            self.add_box(
                (cx, ry, rz),
                (width * 0.92, radius * 0.14, radius * 0.16),
                MAT_CARBON,
                rot=(-ang, 0.0, 0.0),
            )

    def build(self, preset: str, seed: int, scale: float) -> MeshData:
        verts = np.vstack(self._verts).astype(np.float32)
        faces = np.vstack(self._faces).astype(np.uint32)
        normals = np.vstack(self._normals).astype(np.float32)
        colors = np.vstack(self._colors).astype(np.float32)
        emissive = np.concatenate(self._emissive).astype(np.float32)
        mat_ids = np.concatenate(self._mat_ids).astype(np.uint8)

        # Center X and Z and place the lowest point at Y = 0. Apply the factor
        # to this same reference geometry for both the file and its reported size.
        factor = _scale_factor(scale)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        shift = np.array(
            [0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2])], dtype=np.float32
        )
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                verts = (verts - shift) * np.float32(factor)
                dims = np.ptp(verts, axis=0)
        except FloatingPointError as exc:
            raise ValueError("scale would overflow the float32 model coordinates or dimensions") from exc
        return MeshData(
            vertices=verts,
            faces=faces,
            normals=normals,
            colors=colors,
            emissive=emissive,
            material_ids=mat_ids,
            part_count=self.part_count,
            preset=preset,
            seed=seed,
            dimensions_m=(float(dims[0]), float(dims[1]), float(dims[2])),
        )


# ---------------------------------------------------------------------------
# 6 Aerospace Vehicle Builders
# ---------------------------------------------------------------------------


def _build_starship_heavy(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    segs = max(16, int(28 * detail))
    r = 4.5

    # Launch ring mount at base
    b.add_torus((0.0, 1.2, 0.0), r * 1.18, 0.55, segs, 8, MAT_CARBON, smooth=False)
    for i in range(6):
        ang = i * math.pi / 3.0
        px, pz = math.cos(ang) * r * 1.18, math.sin(ang) * r * 1.18
        b.add_frustum((px, 0.0, pz), (px, 1.2, pz), 0.42, 0.35, 8, MAT_TRUSS, smooth=False)

    # Main stainless-steel cylindrical fuselage + ogive nosecone
    profile: list[tuple[float, float]] = [(r * 0.94, 3.2), (r, 3.8)]
    for y in np.linspace(4.0, 34.0, 11):
        profile.append((r, float(y)))
    # Tangent ogive nosecone (y = 34..50)
    for k in range(1, 10):
        t = k / 9.0
        y = 34.0 + 16.0 * t
        rad = max(0.18, r * (1.0 - t**1.85) ** 0.62)
        profile.append((rad, float(y)))
    b.add_lathe(profile, segs, MAT_STEEL, smooth=True, cap_bottom=True, cap_top=True)

    # Subtle weld-ring bands along the stainless hull
    for y in np.linspace(8.0, 32.0, 7):
        b.add_torus((0.0, float(y), 0.0), r + 0.05, 0.11, segs, 6, MAT_TITANIUM, smooth=False)

    # Black ceramic heat-shield belly covering the -Z half (phi: pi .. 2*pi)
    tile_profile = [(rad + 0.11, y) for rad, y in profile[1:-1]]
    b.add_lathe(
        tile_profile,
        max(10, segs // 2),
        MAT_CERAMIC,
        smooth=False,
        phi_start=math.pi * 1.03,
        phi_end=math.pi * 1.97,
    )

    # Dorsal raceway spine on +Z steel side
    b.add_box((0.0, 19.0, r + 0.16), (0.65, 29.0, 0.42), MAT_TRUSS, subdiv=(1, 6, 1))

    # Cockpit/cabin window strip on upper +Z nose
    for i in range(5):
        ang = math.radians(-28 + i * 14)
        wx = math.sin(ang) * (r * 0.89)
        wz = math.cos(ang) * (r * 0.89)
        b.add_box((wx, 38.5, wz), (0.65, 1.35, 0.35), MAT_GLOW_AMBER, rot=(0.0, ang, 0.0))

    # Forward aero flaps (swept & hinged)
    fwd_span = 4.6 * span
    for side in (-1, 1):
        b.add_wing(
            (side * (r * 0.72), 41.2, -0.35),
            fwd_span,
            root_chord=6.2,
            tip_chord=2.1,
            thickness=0.58,
            mat_id=MAT_CERAMIC,
            sweep_z=-0.5,
            dihedral_y=-1.4,
            side=side,
            rot=(0.5 * math.pi, 0.0, 0.0),
            span_segs=3,
        )
        # Flap aero-hinge fairing
        b.add_frustum(
            (side * (r * 0.74), 38.2, -0.3),
            (side * (r * 0.74), 44.2, -0.3),
            0.48,
            0.34,
            10,
            MAT_STEEL,
        )

    # Large aft aero flaps
    aft_span = 6.8 * span
    for side in (-1, 1):
        b.add_wing(
            (side * (r * 0.96), 12.2, -0.45),
            aft_span,
            root_chord=13.5,
            tip_chord=5.4,
            thickness=0.82,
            mat_id=MAT_CERAMIC,
            sweep_z=-0.6,
            dihedral_y=-1.6,
            side=side,
            rot=(0.5 * math.pi, 0.0, 0.0),
            span_segs=4,
        )
        b.add_frustum(
            (side * (r * 0.96), 5.6, -0.45),
            (side * (r * 0.96), 18.8, -0.45),
            0.65,
            0.52,
            10,
            MAT_STEEL,
        )

    # 6-bell Raptor engine cluster (3 inner sea-level + 3 outer vacuum bells)
    bell_inner = [(0.34, 3.3), (0.28, 2.9), (0.58, 2.2), (0.86, 1.4)]
    bell_vac = [(0.42, 3.3), (0.36, 2.8), (0.86, 1.9), (1.28, 1.0)]
    for i in range(3):
        ang = i * (2.0 * math.pi / 3.0) + rng.uniform(-0.08, 0.08)
        ix, iz = math.cos(ang) * 1.15, math.sin(ang) * 1.15
        b.add_lathe(bell_inner, 14, MAT_CARBON, center=(ix, 0.0, iz), smooth=True)
        b.add_frustum((ix, 1.45, iz), (ix, 2.6, iz), 0.72, 0.25, 12, MAT_GLOW_CYAN, smooth=True)

        ang2 = ang + math.pi / 3.0
        ox, oz = math.cos(ang2) * 2.75, math.sin(ang2) * 2.75
        b.add_lathe(bell_vac, 16, MAT_TRUSS, center=(ox, 0.0, oz), smooth=True)
        b.add_frustum((ox, 1.05, oz), (ox, 2.5, oz), 1.08, 0.30, 12, MAT_GLOW_CYAN, smooth=True)

    # Seed-varied RCS thruster pods & upper sensor fins
    rcs_h = float(rng.uniform(30.5, 33.0))
    for ang in (0.25 * math.pi, 0.75 * math.pi, 1.25 * math.pi, 1.75 * math.pi):
        px, pz = math.cos(ang) * (r + 0.15), math.sin(ang) * (r + 0.15)
        b.add_box((px, rcs_h, pz), (0.45, 1.15, 0.45), MAT_CARBON, rot=(0.0, -ang, 0.0))


def _build_mars_rover(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    wheel_segs = max(12, int(18 * detail))
    track_x = 1.68 * span
    wheel_r = 0.62
    wheel_w = 0.46
    z_positions = (-2.05, 0.05, 2.05)

    # 6 chunky treaded wheels + rocker-bogie suspension struts
    for side in (-1, 1):
        wx = side * track_x
        for zp in z_positions:
            b.add_wheel((wx, wheel_r, zp), wheel_r, wheel_w, segs=wheel_segs)
            # Vertical steering knuckle
            b.add_frustum((wx, wheel_r, zp), (wx * 0.88, wheel_r + 0.62, zp), 0.11, 0.11, 8, MAT_TRUSS, smooth=False)
        # Main rocker arm (front to pivot)
        pivot = (side * (track_x * 0.74), wheel_r + 0.78, 0.55)
        b.add_frustum((wx * 0.88, wheel_r + 0.62, 2.05), pivot, 0.10, 0.12, 8, MAT_STEEL, smooth=False)
        # Bogie pivot (mid to rear)
        bogie = (side * (track_x * 0.82), wheel_r + 0.68, -1.0)
        b.add_frustum(pivot, bogie, 0.11, 0.10, 8, MAT_STEEL, smooth=False)
        b.add_frustum(bogie, (wx * 0.88, wheel_r + 0.62, 0.05), 0.09, 0.09, 8, MAT_TRUSS, smooth=False)
        b.add_frustum(bogie, (wx * 0.88, wheel_r + 0.62, -2.05), 0.09, 0.09, 8, MAT_TRUSS, smooth=False)
        # Cross-axle to chassis
        b.add_frustum(pivot, (side * 0.95, wheel_r + 0.78, 0.55), 0.12, 0.12, 8, MAT_CARBON, smooth=False)

    # Lower carbon skid chassis
    b.add_box((0.0, 1.18, -0.05), (2.15, 0.48, 4.45), MAT_CARBON, subdiv=(2, 1, 3))
    # Main pressurized titanium cabin
    b.add_box((0.0, 1.88, -0.15), (2.28, 1.05, 3.65), MAT_TITANIUM, subdiv=(2, 1, 3))
    # Chamfered upper roof pod
    b.add_box((0.0, 2.52, -0.25), (1.82, 0.36, 2.75), MAT_STEEL, subdiv=(2, 1, 2))

    # Angled nose & panoramic gold cockpit visor
    b.add_box((0.0, 1.56, 2.08), (2.05, 0.68, 1.05), MAT_TITANIUM, rot=(0.24, 0.0, 0.0))
    b.add_box((0.0, 2.02, 1.88), (1.92, 0.62, 0.88), MAT_GOLD, rot=(0.42, 0.0, 0.0))
    # Warm cabin brow light + twin LED headlights
    b.add_box((0.0, 2.34, 1.62), (1.35, 0.12, 0.16), MAT_GLOW_AMBER)
    for side in (-1, 1):
        b.add_box((side * 0.78, 1.38, 2.55), (0.34, 0.16, 0.14), MAT_GLOW_CYAN)
        # Side airlock / equipment bay trim
        b.add_box((side * 1.16, 1.84, -0.45), (0.08, 0.68, 1.35), MAT_CARBON)

    # High-gain parabolic comms dish on roof mast
    dish_x = float(rng.choice([-0.52, 0.52]))
    b.add_frustum((dish_x, 2.65, -0.85), (dish_x, 3.55, -0.85), 0.10, 0.08, 10, MAT_STEEL)
    dish_prof = [(0.04, 0.0), (0.28, 0.04), (0.56, 0.14), (0.82, 0.30)]
    b.add_lathe(dish_prof, 16, MAT_TITANIUM, center=(dish_x, 3.62, -0.85), rot=(0.55, -0.35 * dish_x, 0.0), smooth=True)
    b.add_frustum((dish_x, 3.62, -0.85), (dish_x, 3.95, -0.45), 0.04, 0.03, 8, MAT_GOLD)

    # Front MastCam stereo camera head
    cam_x = -dish_x * 0.9
    b.add_frustum((cam_x, 2.62, 0.68), (cam_x, 3.42, 0.76), 0.08, 0.07, 8, MAT_STEEL)
    b.add_box((cam_x, 3.50, 0.78), (0.56, 0.24, 0.28), MAT_TITANIUM)
    b.add_box((cam_x - 0.14, 3.50, 0.94), (0.12, 0.12, 0.06), MAT_GLOW_CYAN)
    b.add_box((cam_x + 0.14, 3.50, 0.94), (0.12, 0.12, 0.06), MAT_GLOW_CYAN)

    # Rear RTG nuclear core (angled cylinder + cooling fins + warm glow)
    b.add_frustum((0.0, 1.55, -1.95), (0.0, 2.15, -2.95), 0.34, 0.28, 12, MAT_CARBON, smooth=True)
    b.add_frustum((0.0, 2.08, -2.85), (0.0, 2.22, -3.05), 0.24, 0.16, 10, MAT_GLOW_RAD, smooth=True)
    for i in range(6):
        ang = i * math.pi / 3.0
        b.add_box(
            (math.cos(ang) * 0.42, 1.85 + math.sin(ang) * 0.34, -2.45),
            (0.08, 0.34, 0.95),
            MAT_TRUSS,
            rot=(0.48, 0.0, ang),
        )

    # Rear deployable solar deck wings (clean non-overlapping strut + cobalt panel)
    for side in (-1, 1):
        sx_pos = side * (1.25 + 0.45 * span)
        b.add_frustum((side * 0.95, 2.22, -1.55), (sx_pos, 2.32, -1.55), 0.07, 0.06, 8, MAT_GOLD)
        b.add_box(
            (sx_pos, 2.42, -1.55),
            (1.35 * span, 0.09, 1.55),
            MAT_SOLAR,
            rot=(0.12, 0.0, -side * 0.16),
            subdiv=(2, 1, 2),
        )


def _build_orbital_ring(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    major_segs = max(24, int(36 * detail))
    minor_segs = max(10, int(14 * detail))
    ring_r = 34.0 * (0.85 + 0.15 * span)
    tube_r = 4.2
    cy = 38.0

    # Main artificial-gravity habitat torus (horizontal around Y, slight heroic tilt via camera)
    b.add_torus((0.0, cy, 0.0), ring_r, tube_r, major_segs, minor_segs, MAT_TITANIUM, smooth=True)
    # Dark outer structural keel band
    b.add_torus((0.0, cy, 0.0), ring_r + tube_r * 0.88, 0.72, major_segs, 8, MAT_CARBON, smooth=False)
    # Glowing viewport window rings (upper & lower bands)
    b.add_torus((0.0, cy + tube_r * 0.56, 0.0), ring_r + tube_r * 0.78, 0.42, major_segs, 6, MAT_GLOW_AMBER, smooth=False)
    b.add_torus((0.0, cy - tube_r * 0.56, 0.0), ring_r + tube_r * 0.78, 0.42, major_segs, 6, MAT_GLOW_CYAN, smooth=False)

    # Structural bulkheads around the torus
    n_ribs = 12
    for i in range(n_ribs):
        ang = (2.0 * math.pi * i) / n_ribs
        rx, rz = math.cos(ang) * ring_r, math.sin(ang) * ring_r
        b.add_torus(
            (rx, cy, rz),
            tube_r * 1.07,
            0.55,
            12,
            6,
            MAT_TRUSS,
            rot=(0.0, -ang + 0.5 * math.pi, 0.5 * math.pi),
            smooth=False,
        )

    # Central docking hub & rotating bearing column
    b.add_frustum((0.0, cy - 16.0, 0.0), (0.0, cy + 16.0, 0.0), 6.2, 6.2, 20, MAT_STEEL, rings=3)
    b.add_frustum((0.0, cy + 16.0, 0.0), (0.0, cy + 22.5, 0.0), 4.2, 2.4, 16, MAT_TITANIUM)
    b.add_frustum((0.0, cy - 22.5, 0.0), (0.0, cy - 16.0, 0.0), 2.6, 4.4, 16, MAT_TITANIUM)
    # Docking collar glowing rings & top spire
    b.add_torus((0.0, cy + 21.8, 0.0), 2.6, 0.45, 16, 6, MAT_GLOW_CYAN, smooth=False)
    b.add_frustum((0.0, cy + 22.5, 0.0), (0.0, cy + 31.0, 0.0), 0.48, 0.14, 10, MAT_TRUSS)
    b.add_sphere((0.0, cy + 31.4, 0.0), 0.85, 8, 12, MAT_GLOW_CYAN)

    # 4 radial spokes connecting hub to torus
    spoke_offset = float(rng.uniform(0.0, 0.25 * math.pi))
    for i in range(4):
        ang = spoke_offset + i * 0.5 * math.pi
        dx, dz = math.cos(ang), math.sin(ang)
        p0 = (dx * 5.8, cy, dz * 5.8)
        p1 = (dx * (ring_r - tube_r * 0.85), cy, dz * (ring_r - tube_r * 0.85))
        b.add_frustum(p0, p1, 1.85, 1.85, 12, MAT_STEEL, rings=4)
        # Upper & lower truss tie-rods
        b.add_frustum((dx * 5.8, cy + 7.5, dz * 5.8), (dx * (ring_r - 2.0), cy + 1.8, dz * (ring_r - 2.0)), 0.55, 0.45, 8, MAT_TRUSS, rings=3)
        b.add_frustum((dx * 5.8, cy - 7.5, dz * 5.8), (dx * (ring_r - 2.0), cy - 1.8, dz * (ring_r - 2.0)), 0.55, 0.45, 8, MAT_TRUSS, rings=3)

    # Twin massive solar-array wings extending above/below hub along X
    wing_span = 44.0 * span
    b.add_frustum((-wing_span - 8.0, cy + 11.5, 0.0), (wing_span + 8.0, cy + 11.5, 0.0), 0.85, 0.85, 10, MAT_GOLD, rings=6)
    for side in (-1, 1):
        for bay in range(4):
            bx = side * (14.5 + bay * (wing_span * 0.22))
            bw = wing_span * 0.19
            for z_off in (-7.2, 7.2):
                b.add_box((bx, cy + 11.5, z_off), (bw, 0.42, 11.2), MAT_SOLAR, subdiv=(2, 1, 2))


def _build_fusion_cruiser(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    segs = max(14, int(22 * detail))
    cy = 24.0

    # Forward command pod (+Z nose)
    nose_prof = [(1.8, 0.0), (3.4, 3.5), (3.9, 10.0), (2.6, 16.5), (0.35, 22.0)]
    b.add_lathe(nose_prof, segs, MAT_TITANIUM, center=(0.0, cy, 46.0), rot=(0.5 * math.pi, 0.0, 0.0), smooth=True, cap_bottom=True)
    # Bridge glowing viewport band & forward sensor needle
    b.add_box((0.0, cy + 2.4, 56.5), (4.6, 1.0, 2.2), MAT_GLOW_AMBER)
    b.add_frustum((0.0, cy, 67.5), (0.0, cy, 76.0), 0.32, 0.08, 8, MAT_STEEL)

    # Forward rotating crew centrifuge ring (perpendicular to Z)
    cent_z = 36.0
    cent_r = 13.5 * (0.9 + 0.1 * span)
    b.add_torus((0.0, cy, cent_z), cent_r, 2.1, max(20, segs), 10, MAT_TITANIUM, rot=(0.5 * math.pi, 0.0, 0.0), smooth=True)
    b.add_torus((0.0, cy, cent_z), cent_r + 1.85, 0.35, max(20, segs), 6, MAT_GLOW_AMBER, rot=(0.5 * math.pi, 0.0, 0.0), smooth=False)
    for i in range(3):
        ang = i * (2.0 * math.pi / 3.0) + 0.3
        dx, dy = math.cos(ang), math.sin(ang)
        b.add_frustum((0.0, cy, cent_z), (dx * (cent_r - 1.5), cy + dy * (cent_r - 1.5), cent_z), 0.95, 0.85, 8, MAT_STEEL, rings=3)
    b.add_frustum((0.0, cy, cent_z - 3.5), (0.0, cy, cent_z + 3.5), 3.4, 3.4, 16, MAT_CARBON)

    # Open-frame central truss spine (z = -38..+46)
    z0, z1 = -38.0, 46.0
    truss_w = 2.6
    corners = [(-truss_w, -truss_w), (truss_w, -truss_w), (truss_w, truss_w), (-truss_w, truss_w)]
    for cx, dy in corners:
        b.add_frustum((cx, cy + dy, z0), (cx, cy + dy, z1), 0.45, 0.45, 8, MAT_TRUSS, rings=8)
    for zf in np.linspace(z0 + 4.0, z1 - 4.0, 9):
        b.add_box((0.0, cy, float(zf)), (truss_w * 2.2, truss_w * 2.2, 0.65), MAT_CARBON)

    # 4 spherical D-He3 cryogenic propellant tanks in gold Kapton foil
    tank_z_positions = (18.0, 8.0, -2.0, -12.0)
    for idx, tz in enumerate(tank_z_positions):
        side = 1 if idx % 2 == 0 else -1
        r_tank = float(rng.uniform(4.1, 4.7))
        b.add_sphere((side * 5.2, cy, tz), r_tank, 10, 16, MAT_GOLD)
        b.add_sphere((-side * 5.2, cy, tz), r_tank, 10, 16, MAT_GOLD)
        b.add_torus((side * 5.2, cy, tz), r_tank * 1.03, 0.28, 16, 6, MAT_STEEL, smooth=False)
        b.add_torus((-side * 5.2, cy, tz), r_tank * 1.03, 0.28, 16, 6, MAT_STEEL, smooth=False)

    # 4 HUGE glowing red-orange waste-heat radiator wings (thermal gradient root -> tip!)
    rad_span = 26.0 * span
    rad_angles = (0.32, -0.32)
    for side in (-1, 1):
        for roll in rad_angles:
            b.add_wing(
                (side * 3.0, cy, -16.0),
                rad_span,
                root_chord=28.0,
                tip_chord=16.0,
                thickness=0.65,
                mat_id=MAT_GLOW_RAD,
                color=(1.00, 0.66, 0.24),
                tip_color=(0.78, 0.12, 0.08),
                sweep_z=-7.5,
                dihedral_y=0.0,
                side=side,
                rot=(0.0, 0.0, side * roll),
                emissive=0.95,
                span_segs=5,
            )
            # Dark structural radiator edge booms
            ex = side * (3.0 + rad_span * math.cos(roll))
            ey = cy + rad_span * math.sin(roll)
            b.add_frustum((side * 3.0, cy, -2.0), (ex, ey, -15.5), 0.36, 0.26, 8, MAT_CARBON, rings=3)
            b.add_frustum((side * 3.0, cy, -30.0), (ex, ey, -31.5), 0.36, 0.26, 8, MAT_CARBON, rings=3)

    # Direct-Fusion reactor core & superconducting magnetic nozzle coils (-Z tail)
    b.add_frustum((0.0, cy, -48.0), (0.0, cy, -34.0), 4.8, 4.2, segs, MAT_CARBON, rings=2)
    coil_specs = [(-51.5, 5.4, 0.75), (-56.5, 6.8, 0.80), (-62.0, 8.5, 0.88), (-68.0, 10.4, 0.95)]
    for cz, cr, mr in coil_specs:
        b.add_torus((0.0, cy, cz), cr, mr, max(18, segs), 8, MAT_STEEL, rot=(0.5 * math.pi, 0.0, 0.0), smooth=True)
    # Struts holding magnetic coils
    for i in range(4):
        ang = i * 0.5 * math.pi + 0.25 * math.pi
        dx, dy = math.cos(ang), math.sin(ang)
        b.add_frustum(
            (dx * 4.5, cy + dy * 4.5, -47.0),
            (dx * 10.4, cy + dy * 10.4, -68.0),
            0.42,
            0.38,
            8,
            MAT_TRUSS,
            rings=3,
        )
    # Glowing cyan-white fusion plasma core & exhaust plume cone
    b.add_frustum((0.0, cy, -69.5), (0.0, cy, -46.5), 7.6, 2.2, 16, MAT_GLOW_CYAN, smooth=True, cap0=False)
    b.add_frustum((0.0, cy, -76.0), (0.0, cy, -52.0), 3.6, 1.4, 14, MAT_GLOW_CYAN, color=(0.75, 0.97, 1.0), smooth=True)


def _build_lunar_habitat(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    dome_lon = max(14, int(20 * detail))
    dome_lat = max(6, int(9 * detail))

    # Grounded octagonal lunar regolith foundation pad
    b.add_frustum((0.0, 0.0, 0.0), (0.0, 0.75, 0.0), 19.5 * (0.9 + 0.1 * span), 18.6 * (0.9 + 0.1 * span), 12, MAT_REGOLITH, smooth=False)

    def add_geodesic_dome(cx: float, cz: float, r: float) -> None:
        # Base foundation collar
        b.add_frustum((cx, 0.65, cz), (cx, 1.85, cz), r * 1.04, r * 1.02, dome_lon, MAT_CARBON, smooth=False)
        # Main faceted geodesic titanium dome
        b.add_sphere((cx, 1.75, cz), r, dome_lat, dome_lon, MAT_TITANIUM, smooth=False, hemisphere=True, scale_xyz=(1.0, 0.86, 1.0))
        # Structural meridian ribs
        for i in range(6):
            ang = i * (math.pi / 6.0)
            b.add_torus(
                (cx, 1.75, cz),
                r * 1.01,
                0.20,
                16,
                6,
                MAT_TRUSS,
                rot=(0.5 * math.pi, ang, 0.0),
                smooth=False,
            )
        # Warm glowing viewport band
        b.add_torus((cx, 3.1, cz), r * 0.97, 0.34, dome_lon, 6, MAT_GLOW_AMBER, smooth=False)
        # Top cupola hatch
        b.add_frustum((cx, 1.75 + r * 0.82, cz), (cx, 2.35 + r * 0.82, cz), r * 0.24, r * 0.18, 12, MAT_STEEL)

    # Central main dome + 2 secondary modular domes
    add_geodesic_dome(0.0, 0.0, 7.2)
    add_geodesic_dome(-10.8, 5.2, 4.6)
    add_geodesic_dome(10.5, 4.6, 4.2)

    # Pressurized airlock tunnels connecting domes
    for tx, tz, rad in ((-10.8, 5.2, 1.65), (10.5, 4.6, 1.55)):
        b.add_frustum((0.0, 2.55, 0.0), (tx, 2.55, tz), rad, rad, 12, MAT_STEEL, rings=4)
        # Mid-tunnel docking collar
        b.add_frustum((tx * 0.45, 2.55, tz * 0.45), (tx * 0.55, 2.55, tz * 0.55), rad * 1.18, rad * 1.18, 12, MAT_GOLD)
    # Front main EVA airlock vestibule
    b.add_box((0.0, 2.55, 8.6), (3.4, 3.2, 4.2), MAT_STEEL)
    b.add_box((0.0, 2.65, 10.75), (1.8, 2.1, 0.25), MAT_CARBON)
    b.add_box((0.0, 3.85, 10.75), (1.6, 0.26, 0.22), MAT_GLOW_CYAN)

    # High-gain comms mast + parabolic dish + cyan beacon
    mx, mz = 6.4, -7.8
    b.add_frustum((mx, 0.7, mz), (mx, 14.5, mz), 0.75, 0.28, 8, MAT_TRUSS, smooth=False, rings=4)
    dish_prof = [(0.10, 0.0), (0.85, 0.16), (1.75, 0.52), (2.45, 1.05)]
    b.add_lathe(dish_prof, 16, MAT_TITANIUM, center=(mx, 12.2, mz), rot=(0.68, -0.55, 0.0), smooth=True)
    b.add_sphere((mx, 15.1, mz), 0.52, 8, 12, MAT_GLOW_CYAN)

    # Photovoltaic solar farm along rear (-Z)
    n_panels = 5
    spread = 22.0 * span
    for i in range(n_panels):
        px = -0.5 * spread + (i / (n_panels - 1)) * spread
        pz = -12.8 + float(rng.uniform(-0.6, 0.6))
        b.add_frustum((px, 0.7, pz), (px, 2.7, pz), 0.26, 0.22, 8, MAT_TRUSS)
        b.add_box((px, 3.12, pz), (3.6, 0.20, 4.8), MAT_SOLAR, rot=(0.48, 0.0, 0.0), subdiv=(2, 1, 2))

    # Cryo LOX/LH2 storage tanks & cargo crates
    for idx in range(3):
        tx = -9.5 + idx * 2.4
        b.add_sphere((tx, 2.35, -6.2), 1.05, 8, 12, MAT_GOLD)
        b.add_frustum((tx, 0.7, -6.2), (tx, 1.5, -6.2), 0.25, 0.25, 8, MAT_TRUSS)


def _build_vtol_drone(b: MeshBuilder, rng: np.random.Generator, span: float, detail: float) -> None:
    duct_segs = max(16, int(24 * detail))
    fy = 1.15

    # Twin sleek landing skids sitting at y = 0
    for side in (-1, 1):
        b.add_frustum((side * 0.78, 0.10, -1.45), (side * 0.78, 0.10, 1.55), 0.09, 0.09, 8, MAT_TRUSS)
        b.add_frustum((side * 0.78, 0.10, 0.85), (side * 0.52, fy - 0.15, 0.72), 0.07, 0.07, 8, MAT_CARBON)
        b.add_frustum((side * 0.78, 0.10, -0.85), (side * 0.52, fy - 0.15, -0.72), 0.07, 0.07, 8, MAT_CARBON)

    # Faceted stealth carbon-slate fuselage
    b.add_box((0.0, fy, 0.0), (1.18, 0.58, 3.25), MAT_CARBON, subdiv=(2, 1, 3))
    # Tapered chined nose & tailcone
    nose_prof = [(0.62, 0.0), (0.48, 0.75), (0.24, 1.45), (0.06, 1.85)]
    b.add_lathe(nose_prof, 8, MAT_CARBON, center=(0.0, fy - 0.02, 1.58), rot=(0.5 * math.pi, 0.0, 0.0), smooth=False)
    tail_prof = [(0.55, 0.0), (0.36, 0.85), (0.16, 1.65)]
    b.add_lathe(tail_prof, 8, MAT_CARBON, center=(0.0, fy + 0.04, -1.58), rot=(-0.5 * math.pi, 0.0, 0.0), smooth=False)
    # Dorsal avionics spine & gold-tinted sensor brow
    b.add_box((0.0, fy + 0.36, 0.25), (0.72, 0.24, 2.15), MAT_TITANIUM)
    b.add_box((0.0, fy + 0.28, 1.42), (0.64, 0.16, 0.55), MAT_GOLD, rot=(0.35, 0.0, 0.0))

    # Under-nose electro-optical recon turret
    b.add_sphere((0.0, fy - 0.42, 1.68), 0.30, 8, 12, MAT_CERAMIC)
    b.add_sphere((0.0, fy - 0.42, 1.94), 0.13, 6, 10, MAT_GLOW_CYAN)

    # Swept forward & aft tandem wing booms + 4 articulated ducted tiltrotors
    boom_span = 2.15 * span
    tilt_deg = float(rng.uniform(8.0, 22.0))
    tilt_rad = math.radians(tilt_deg)
    rotor_stations = [
        (1.05, 0.85, 0.62, -0.35),   # forward wings (z, root_chord, tip_chord, sweep)
        (-1.15, 0.92, 0.66, 0.25),   # aft wings
    ]
    for z_pos, r_chord, t_chord, sweep in rotor_stations:
        for side in (-1, 1):
            b.add_wing(
                (side * 0.52, fy + 0.08, z_pos),
                boom_span,
                root_chord=r_chord,
                tip_chord=t_chord,
                thickness=0.18,
                mat_id=MAT_CARBON,
                sweep_z=sweep,
                dihedral_y=0.12,
                side=side,
                span_segs=3,
            )
            # Ducted tiltrotor nacelle at wingtip
            nx = side * (0.52 + boom_span + 0.45)
            ny = fy + 0.22
            nz = z_pos + sweep
            # Outer carbon shroud torus
            b.add_torus((nx, ny, nz), 0.68, 0.14, duct_segs, 8, MAT_TITANIUM, rot=(tilt_rad, 0.0, 0.0), smooth=True)
            # Inner glowing cyan status ring
            b.add_torus((nx, ny, nz), 0.56, 0.04, duct_segs, 6, MAT_GLOW_CYAN, rot=(tilt_rad, 0.0, 0.0), smooth=False)
            # Central motor hub
            b.add_frustum((nx, ny - 0.20, nz), (nx, ny + 0.22, nz), 0.16, 0.13, 10, MAT_CARBON)
            # 4 rotor blades
            for k in range(4):
                bang = k * 0.5 * math.pi + 0.35
                b.add_box(
                    (nx + math.cos(bang) * 0.28, ny + 0.02, nz + math.sin(bang) * 0.28),
                    (0.52, 0.03, 0.11),
                    MAT_STEEL,
                    rot=(tilt_rad, -bang, 0.15),
                )

    # Twin canted V-tail stabilizers
    for side in (-1, 1):
        b.add_wing(
            (side * 0.22, fy + 0.12, -2.55),
            1.15 * (0.85 + 0.15 * span),
            root_chord=0.88,
            tip_chord=0.42,
            thickness=0.10,
            mat_id=MAT_TITANIUM,
            sweep_z=-0.42,
            dihedral_y=0.72,
            side=side,
            span_segs=2,
        )
        # Wingtip cyan nav lights
        b.add_box((side * (0.52 + boom_span + 1.12), fy + 0.22, 0.70), (0.12, 0.08, 0.18), MAT_GLOW_CYAN)


_BUILDERS = {
    "starship-heavy": _build_starship_heavy,
    "mars-rover": _build_mars_rover,
    "orbital-ring": _build_orbital_ring,
    "fusion-cruiser": _build_fusion_cruiser,
    "lunar-habitat": _build_lunar_habitat,
    "vtol-drone": _build_vtol_drone,
}


def generate_vehicle(
    preset: str = "starship-heavy",
    *,
    seed: int = 42,
    scale: float = 1.0,
    span: float = 1.0,
    detail: float = 1.0,
) -> MeshData:
    """Generate a deterministic hard-surface 3D aerospace vehicle mesh."""
    get_preset(preset)  # validates preset key
    if not all(math.isfinite(x) for x in (scale, span, detail)):
        raise ValueError("scale, span and detail must be finite")
    scale = _scale_factor(scale)
    span = float(np.clip(span, 0.5, 2.0))
    detail = float(np.clip(detail, 0.5, 1.5))

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    builder = MeshBuilder()
    _BUILDERS[preset](builder, rng, span, detail)
    return builder.build(preset=preset, seed=int(seed), scale=scale)
