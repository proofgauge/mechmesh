# mechmesh

**Commercial-use, MIT-licensed procedural 3D spacecraft, Mars rover, and orbital-architecture mesh generator** with valid **binary glTF 2.0 (`.glb`)** and **Wavefront (`.obj` + `.mtl`)** export, CPU-only aerospace-hangar preview renderer, and dark-mode local web studio.

Part of the `proofgauge` commercial-use procedural 3D ecosystem alongside [citymesh](https://github.com/proofgauge/citymesh), [terramesh](https://github.com/proofgauge/terramesh), and [floramesh](https://github.com/proofgauge/floramesh).

![mechmesh turntable demo](docs/demo.gif)

## Features

- **100% Pure Python + NumPy + Pillow (CPU-only)** — zero GPU, zero Blender headless dependency, deterministic from any integer seed.
- **Commercial-Use Ready (MIT License)** — procedurally synthesized hard-surface geometry with crisp outward normals and linear PBR vertex colors.
- **Valid glTF 2.0 Binary (`.glb`) & Wavefront (`.obj` + `.mtl`)** — drag-and-drop directly into Blender, Unity, Unreal Engine, Godot, and Three.js.
- **6 Iconic Aerospace Presets** — orbital launch vehicle, 6-wheel Mars rover, rotating artificial-gravity torus station, deep-space direct-fusion cruiser, geodesic lunar base, and quad-tiltrotor VTOL drone.
- **Dark-Mode Local Web Studio (`mechmesh studio`)** — real-time turntable preview, interactive sliders for Seed / Scale / Span / Detail / Pitch, and one-click `.glb`, `.obj`, and `.png` export.

## All 6 Aerospace Presets

![mechmesh 3x2 proof sheet](docs/proof-sheet.png)

| Preset | Vehicle Class | Highlights |
| :--- | :--- | :--- |
| `starship-heavy` | Orbital Launch Vehicle | Stainless-steel ogive hull, weld rings, black ceramic heat-shield belly, forward/aft aero flaps, 6-bell Raptor cluster |
| `mars-rover` | Pressurized Surface Rover | 6-wheel articulated rocker-bogie suspension, gold panoramic cockpit visor, parabolic comms dish, MastCam, rear RTG & solar deck |
| `orbital-ring` | Rotating Habitat Station | Artificial-gravity segmented torus with viewport bands, 4 radial transfer spokes, docking hub, twin cobalt solar-array wings |
| `fusion-cruiser` | Interplanetary DFD Vessel | Forward crew centrifuge, open truss spine, Kapton D-He3 tanks, glowing red-hot thermal radiator wings, magnetic fusion plasma nozzle |
| `lunar-habitat` | Modular Geodesic Base | Ribbed pressurized geodesic domes, airlock tunnels, EVA vestibule, comms mast, cryo tanks & angled photovoltaic solar farm |
| `vtol-drone` | Quad-Tiltrotor Aerospace UAV | Faceted carbon-slate fuselage, EO/IR nose turret, swept tandem booms, 4 articulated ducted tiltrotors & canted V-tail |

## Quick Start

```bash
pip install -e .

# List presets
mechmesh list

# Export a binary glTF 2.0 (.glb) ready for Blender / Unity / Unreal / Godot / Three.js
mechmesh export --preset starship-heavy --seed 42 --format glb -o starship.glb

# Export Wavefront .obj + .mtl
mechmesh export --preset mars-rover --seed 7 --span 1.15 --format obj -o rover.obj

# Render a dark aerospace-hangar PNG preview
mechmesh render --preset fusion-cruiser --azimuth 42 --pitch 20 -o cruiser.png

# Generate the 3x2 proof sheet or turntable demo GIF
mechmesh sheet -o docs/proof-sheet.png
mechmesh demo -o docs/demo.gif

# Launch the interactive dark-mode local studio
mechmesh studio --port 8765
```

## Importing into 3D Engines & DCC Tools

Every `.glb` uses standard right-handed **Y-up** coordinates in meters, ground-aligned at `y = 0`, with per-vertex `POSITION`, `NORMAL`, and linear `COLOR_0`:

- **Blender**: `File → Import → glTF 2.0 (.glb/.gltf)`. Vertex colors appear automatically via the `Attribute` (`COLOR_0`) node in the Principled BSDF shader.
- **Unity**: Drag `.glb` into `Assets/` (with `glTFast` or `UniGLTF`), or drop `.obj` + `.mtl` directly.
- **Unreal Engine**: Drag `.glb` into the Content Browser (native glTF importer); enable **Vertex Color Import Option → Replace**.
- **Godot 4**: Drop `.glb` into `res://` — Godot imports PBR vertex colors and normals natively.
- **Three.js**: Load directly with `GLTFLoader`; `material.vertexColors` is enabled automatically by glTF `COLOR_0`.

## License

MIT License — see [LICENSE](LICENSE). Free for personal and commercial projects.
