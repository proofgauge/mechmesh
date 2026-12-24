"""Declarative aerospace vehicle presets for mechmesh."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VehiclePreset:
    key: str
    title: str
    vehicle_class: str
    tagline: str
    default_azimuth: float
    default_pitch: float
    accent_hex: str
    nominal_length_m: float


PRESET_LIST: tuple[VehiclePreset, ...] = (
    VehiclePreset(
        key="starship-heavy",
        title="Starship Heavy",
        vehicle_class="ORBITAL LAUNCH VEHICLE",
        tagline="Stainless-steel ogive hull, ceramic heat-shield belly, forward/aft aero flaps & 6-bell engine cluster",
        default_azimuth=38.0,
        default_pitch=16.0,
        accent_hex="#38bdf8",
        nominal_length_m=50.0,
    ),
    VehiclePreset(
        key="mars-rover",
        title="Mars Rover",
        vehicle_class="PRESSURIZED SURFACE ROVER",
        tagline="6-wheel rocker-bogie suspension, panoramic gold cockpit visor, high-gain comms dish & RTG solar deck",
        default_azimuth=36.0,
        default_pitch=22.0,
        accent_hex="#f59e0b",
        nominal_length_m=6.4,
    ),
    VehiclePreset(
        key="orbital-ring",
        title="Orbital Ring",
        vehicle_class="ROTATING HABITAT STATION",
        tagline="Artificial-gravity segmented torus, radial transfer spokes, docking hub & twin solar-array wings",
        default_azimuth=32.0,
        default_pitch=28.0,
        accent_hex="#22d3ee",
        nominal_length_m=120.0,
    ),
    VehiclePreset(
        key="fusion-cruiser",
        title="Fusion Cruiser",
        vehicle_class="INTERPLANETARY DFD VESSEL",
        tagline="Forward crew centrifuge, truss spine, glowing red-hot radiator wings & magnetic fusion plasma nozzle",
        default_azimuth=42.0,
        default_pitch=20.0,
        accent_hex="#fb7185",
        nominal_length_m=145.0,
    ),
    VehiclePreset(
        key="lunar-habitat",
        title="Lunar Habitat",
        vehicle_class="MODULAR GEODESIC BASE",
        tagline="Ribbed pressurized domes, airlock tunnels, high-gain comms mast & photovoltaic solar farm",
        default_azimuth=40.0,
        default_pitch=26.0,
        accent_hex="#a78bfa",
        nominal_length_m=38.0,
    ),
    VehiclePreset(
        key="vtol-drone",
        title="VTOL Drone",
        vehicle_class="QUAD-TILTROTOR AEROSPACE UAV",
        tagline="Carbon-slate chined fuselage, optical recon turret, 4 ducted tiltrotors & canted V-tail",
        default_azimuth=34.0,
        default_pitch=22.0,
        accent_hex="#34d399",
        nominal_length_m=4.8,
    ),
)

PRESETS: dict[str, VehiclePreset] = {p.key: p for p in PRESET_LIST}


def list_presets() -> list[VehiclePreset]:
    return list(PRESET_LIST)


def get_preset(key: str) -> VehiclePreset:
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise ValueError(f"Unknown preset {key!r}. Valid presets: {valid}")
    return PRESETS[key]
