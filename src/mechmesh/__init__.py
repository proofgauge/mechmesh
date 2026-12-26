"""mechmesh: Procedural 3D spacecraft, rover & orbital-architecture mesh generator."""

from .exporter import export_glb, export_obj, mesh_to_glb_bytes, mesh_to_obj_mtl, mesh_to_obj_zip
from .generator import MeshData, generate_vehicle
from .presets import PRESETS, VehiclePreset, get_preset, list_presets
from .renderer import render_demo_gif, render_proof_sheet, render_vehicle

__all__ = [
    "PRESETS",
    "MeshData",
    "VehiclePreset",
    "export_glb",
    "export_obj",
    "generate_vehicle",
    "get_preset",
    "list_presets",
    "mesh_to_glb_bytes",
    "mesh_to_obj_mtl",
    "mesh_to_obj_zip",
    "render_demo_gif",
    "render_proof_sheet",
    "render_vehicle",
]

__version__ = "1.0.0"
