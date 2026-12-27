"""Command-line interface for mechmesh."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .exporter import export_glb, export_obj
from .generator import generate_vehicle
from .presets import list_presets
from .renderer import (
    _preview_path,
    _save_preview,
    render_demo_gif,
    render_proof_sheet,
    render_vehicle,
)
from .studio import run_studio


def _add_gen_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", default="starship-heavy", help="Aerospace vehicle preset key")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--scale", type=float, default=1.0, help="Positive multiplier for all three model dimensions")
    parser.add_argument("--span", type=float, default=1.0, help="Wing/fin/solar/track span multiplier (clamped to 0.5..2.0)")
    parser.add_argument("--detail", type=float, default=1.0, help="Geometry tessellation level (clamped to 0.5..1.5)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mechmesh",
        description="Procedural 3D spacecraft, Mars rover & orbital-architecture mesh generator (.glb / .obj).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available aerospace vehicle presets")

    p_exp = sub.add_parser("export", help="Generate and export a 3D mesh (.glb or .obj/.mtl)")
    _add_gen_args(p_exp)
    p_exp.add_argument("--format", choices=("glb", "obj"), help="Defaults to .glb or .obj suffix")
    p_exp.add_argument("--split-materials", action="store_true", help="Preserve editable material slots and emission in GLB")
    p_exp.add_argument("--force", action="store_true", help="Replace existing mesh files")
    p_exp.add_argument("-o", "--output", required=True, help="Output file path")

    p_ren = sub.add_parser("render", help="Render a 3D hangar preview PNG")
    _add_gen_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=640, help="Image height in pixels")
    p_ren.add_argument("--azimuth", type=float, default=None, help="Camera azimuth in degrees")
    p_ren.add_argument("--pitch", type=float, default=None, help="Camera pitch in degrees")
    p_ren.add_argument("--no-hud", action="store_true", help="Disable telemetry HUD overlay")
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_sheet = sub.add_parser("sheet", help="Render 3x2 proof sheet of all 6 presets")
    p_sheet.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path")

    p_demo = sub.add_parser("demo", help="Render turntable demo GIF")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path")

    for output_parser in (p_ren, p_sheet, p_demo):
        output_parser.add_argument("--force", action="store_true", help="Replace an existing preview")

    p_studio = sub.add_parser("studio", help="Launch dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        print(f"mechmesh error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:16s} | {p.vehicle_class:28s} | {p.tagline}")
        return 0

    if args.command == "export":
        kind = Path(args.output).suffix.lstrip(".").lower()
        if args.split_materials and kind != "glb":
            raise ValueError("--split-materials is for GLB. OBJ already includes materials.")
        if kind not in ("glb", "obj") or (args.format and args.format != kind):
            raise ValueError("use .glb or .obj matching the requested format")
        mesh = generate_vehicle(
            args.preset, seed=args.seed, scale=args.scale, span=args.span, detail=args.detail
        )
        if kind == "glb":
            out = export_glb(mesh, args.output, overwrite=args.force, split_materials=args.split_materials)
            print(f"Exported GLB: {out} ({mesh.vertex_count:,} verts, {mesh.face_count:,} tris, {out.stat().st_size:,} bytes)")
        else:
            obj_p, mtl_p = export_obj(mesh, args.output, overwrite=args.force)
            print(f"Exported OBJ: {obj_p} + {mtl_p} ({mesh.vertex_count:,} verts, {mesh.face_count:,} tris)")
        return 0

    if args.command == "render":
        out = _preview_path(args.output, ".png", args.force)
        mesh = generate_vehicle(
            args.preset, seed=args.seed, scale=args.scale, span=args.span, detail=args.detail
        )
        img = render_vehicle(
            mesh,
            width=args.width,
            height=args.height,
            azimuth=args.azimuth,
            pitch=args.pitch,
            show_hud=not args.no_hud,
        )
        _save_preview(img, out, args.force)
        print(f"Rendered PNG: {out} ({args.width}x{args.height})")
        return 0

    if args.command == "sheet":
        out = render_proof_sheet(args.output, seed=args.seed, overwrite=args.force)
        print(f"Rendered proof sheet: {out}")
        return 0

    if args.command == "demo":
        out = render_demo_gif(args.output, seed=args.seed, overwrite=args.force)
        print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
        return 0

    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
