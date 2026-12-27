# mechmesh

**Commercial-use, MIT-licensed procedural 3D spacecraft, Mars rover, and orbital-architecture mesh generator** with valid **binary glTF 2.0 (`.glb`)** and **Wavefront (`.obj` + `.mtl`)** export, CPU-only aerospace-hangar preview renderer, and dark-mode local web studio.

Part of the `proofgauge` commercial-use procedural 3D ecosystem alongside [citymesh](https://github.com/proofgauge/citymesh), [terramesh](https://github.com/proofgauge/terramesh), and [floramesh](https://github.com/proofgauge/floramesh).

![mechmesh turntable demo](docs/demo.gif)

## Features

- **100% Pure Python + NumPy + Pillow (CPU-only)** — zero GPU, zero Blender headless dependency, deterministic from any integer seed.
- **Commercial-Use Ready (MIT License)** — procedurally synthesized hard-surface geometry with crisp outward normals and linear PBR vertex colors.
- **Valid glTF 2.0 Binary (`.glb`) & Wavefront (`.obj` + `.mtl`)** — drag-and-drop directly into Blender, Unity, Unreal Engine, Godot, and Three.js.
- **6 Iconic Aerospace Presets** — orbital launch vehicle, 6-wheel Mars rover, rotating artificial-gravity torus station, deep-space direct-fusion cruiser, geodesic lunar base, and quad-tiltrotor VTOL drone.
- **Dark-Mode Local Web Studio (`mechmesh studio`)** — real-time turntable preview, interactive sliders for Seed / Scale / Span / Detail / Pitch, and one-click GLB, zipped OBJ + MTL, and PNG export.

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
mechmesh sheet -o proof-sheet.png
mechmesh demo -o demo.gif

# Launch the interactive dark-mode local studio
mechmesh studio --port 8765
```

## Checking an export

Run in a fresh directory after installing the package. The CLI infers the
format from the filename. An explicit `--format` must match it.

```sh
mechmesh export --preset mars-rover --seed 42 -o rover.obj
mechmesh export --preset mars-rover --seed 42 -o rover.glb
head -n 5 rover.obj
```

Earlier releases wrote GLB bytes to `rover.obj` when `--format` was omitted.
The OBJ now contains `mtllib rover.mtl` and 2,536 triangles. Keep both
siblings together. Studio downloads a ZIP containing the same pair.
The original `/api/export.obj` and companion `/api/export.mtl` accept the
same query as `/api/export.zip`.

- Mesh, preview, sheet and demo exports from the CLI preserve existing files by default. Pass
  `--force` to replace the selected output and its companion, if any.
  Python callers can pass `overwrite=False` to `export_obj` or `export_glb`.
  The default Python behavior still allows replacement.
- Use simple filenames without spaces or `#` for OBJ and MTL interoperability.
  Export validates indices, normals, colors and finite geometry before writing.
  Both files are staged before replacement. On a write error or Ctrl-C
  during publication, the exporter attempts to restore both previous files
  and removes newly created outputs. If restoration also fails, the error
  names a `.mechmesh-*` folder. Check its `previous/` subdirectory for the
  remaining originals before retrying. Use one writer per destination.
  Two separate files cannot be replaced atomically as a pair across a forced
  process exit or power loss. No-clobber creation requires hard links.
- Coordinates are in meters with Y up. Select those settings when importing
  unitless OBJ. The default GLB uses a shared PBR material and baked vertex colors.
  OBJ has named materials, and support for vertex colors varies by reader.
  Outward ring normals and closed sphere poles improve shading. These
  assembled visual models can contain intersecting parts and open surfaces.

Run `python -m pip install -e '.[dev]'` followed by
`python -m pytest -W error tests/test_interop.py` to check orientation,
float32 round trips, rollback and Studio downloads. Node.js enables the
optional syntax check for Studio's embedded script.

## Matching model size to the scene

`--scale` multiplies the X, Y and Z dimensions in meters. Earlier versions
silently limited this factor to 0.25–4, so a requested tenth-scale model
came out 2.5 times too large. These exports now both measure approximately
0.477655 × 0.436636 × 0.586926 m, with the lowest vertex at Y = 0.

```sh
mechmesh export --preset mars-rover --seed 42 --detail 0.5 --scale 0.1 -o small.glb
mechmesh export --preset mars-rover --seed 42 --detail 0.5 --scale 0.1 -o small.obj
```

Use a positive, finite factor in the normal float32 range. Coordinates and
dimensions must fit in float32. An invalid factor or overflow exits with
code 2 and leaves the output intact, even with `--force`. The preview camera
fits miniature models to the frame while keeping the original meter values
in the readout. The separate shape controls still clamp `--span` to 0.5–2
and `--detail` to 0.5–1.5.

Run `python -m pytest -W error tests/test_scale_and_recovery.py` to read
back both formats and test write failures and interruptions in a temporary
directory.

## Editable GLB materials

To adjust a surface independently in a 3D editor, check **Editable GLB
materials and emission** in Studio or run the following commands.

```sh
mechmesh export --preset mars-rover --seed 42 --split-materials -o rover-materials.glb
python -m pytest -W error tests/test_materials.py
```

The example imports as 10 named material slots and 2,536 triangles in Blender
4.3.2. The default GLB keeps its original single material. The split option
compacts each primitive and uses 16-bit indices where possible. Colors are
linear vertex attributes. Each glowing material uses the mean linear emitted
color of its vertices for the glTF `emissiveFactor`. Spatially varying
emission is approximated and bloom depends on the viewer.

Use `split_materials=True` in `export_glb` or `mesh_to_glb_bytes`, or add
`materials=split` to Studio's GLB query. OBJ already has named groups.
Studio queues only the latest pending camera view and reuses statistics
as the camera turns. Demo GIFs round cumulative playback time to the
nearest centisecond. For instance 54 frames at 24 fps now span 2.25 s.
Some viewers clamp short delays.

## Importing into 3D Engines & DCC Tools

Every `.glb` uses standard right-handed **Y-up** coordinates in meters, ground-aligned at `y = 0`, with per-vertex `POSITION`, `NORMAL`, and linear `COLOR_0`:

- **Blender**: `File → Import → glTF 2.0 (.glb/.gltf)`. Vertex colors appear automatically via the `Attribute` (`COLOR_0`) node in the Principled BSDF shader.
- **Unity**: Drag `.glb` into `Assets/` (with `glTFast` or `UniGLTF`), or drop `.obj` + `.mtl` directly.
- **Unreal Engine**: Drag `.glb` into the Content Browser (native glTF importer); enable **Vertex Color Import Option → Replace**.
- **Godot 4**: Drop `.glb` into `res://` — Godot imports PBR vertex colors and normals natively.
- **Three.js**: Load directly with `GLTFLoader`; `material.vertexColors` is enabled automatically by glTF `COLOR_0`.

## License

MIT License — see [LICENSE](LICENSE). Free for personal and commercial projects.

### Checking long preset names

The Studio list keeps full preset names while fitting the current window. With
Studio running on loopback and Playwright installed for testing, run the check
from the repository root, substituting the address printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

The test opens Chromium, checks eight widths from 320 to 1280 px and switches
presets at the narrowest width. Set `STUDIO_BROWSER` to `webkit` or `firefox`
to use the corresponding installed Playwright browser.
