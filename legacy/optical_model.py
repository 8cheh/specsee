"""Geometry and thin-film model for a tabletop partial-film mirror.

Coordinates (mm): tabletop z=0; mirror plane y=0; camera and object y>0.
The camera sits on the mirror centerline. A cube faces the mirror, and each
specular ray is traced from that face to the mirror and on to the camera.
The lower mirror section is coated. A coated hit splits into two coherent
partial waves that leave along the same ray: reflection at the film surface,
and transmission into the film followed by reflection from the mirror backing.
An uncoated hit is a single mirror-surface reflection. The camera records
wavelength-resolved intensity for these three returns.

Run: python legacy/optical_model.py [optional-config.json]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Setup:
    # Geometry in mm. These defaults are illustrative, not measured.
    mirror_width_mm: float = 300.0
    mirror_height_mm: float = 400.0
    camera_x_mm: float = 0.0
    camera_y_mm: float = 600.0
    camera_height_mm: float = 450.0
    camera_look_at_xyz_mm: list[float] | None = None
    camera_aperture_diameter_mm: float = 0.0
    camera_aperture_samples: int = 32
    camera_focal_length_mm: float | None = None
    camera_sensor_width_mm: float | None = None
    camera_sensor_height_mm: float | None = None
    camera_resolution_x_px: int | None = None
    camera_resolution_y_px: int | None = None
    camera_principal_point_x_px: float | None = None
    camera_principal_point_y_px: float | None = None
    camera_distortion_k1: float = 0.0
    camera_distortion_k2: float = 0.0
    camera_distortion_k3: float = 0.0
    camera_distortion_p1: float = 0.0
    camera_distortion_p2: float = 0.0
    object_x_mm: float = 0.0
    object_y_mm: float = 200.0
    # Cube center height. The near face then images onto the film boundary.
    object_height_mm: float = 120.83333333333333
    object_width_mm: float = 20.0
    object_height_extent_mm: float = 20.0
    object_depth_mm: float = 20.0
    object_surface_samples_x: int = 5
    object_surface_samples_z: int = 5
    object_motion_min_x_mm: float = -80.0
    object_motion_max_x_mm: float = 80.0
    motion_start_xyz_mm: list[float] | None = None
    motion_end_xyz_mm: list[float] | None = None
    motion_path_samples: int = 9
    film_boundary_height_mm: float = 200.0
    wavelength_start_nm: float = 380.0
    wavelength_end_nm: float = 780.0
    wavelength_step_nm: float = 5.0

    # Coherent thin-film stack, ordered from air toward the mirror backing.
    # A layer may have constant n_real/n_imag or a dispersion table [[nm, n, k], ...].
    film_layers: list[dict] = field(default_factory=lambda: [
        {"name": "spectral_layer", "n_real": 1.8, "n_imag": 0.0, "thickness_nm": 100.0}
    ])
    ambient_n: float = 1.0
    substrate_n_real: float = 0.15
    substrate_n_imag: float = 4.0
    substrate_dispersion: list[list[float]] | None = None
    rgb_inputs: dict | None = None

    @staticmethod
    def _validate_curve(curve: list, name: str, minimum: float, maximum: float | None) -> None:
        if len(curve) < 2 or any(len(row) != 2 for row in curve):
            raise ValueError(f"{name} must contain [wavelength_nm, value] rows")
        wavelengths = [float(row[0]) for row in curve]
        values = [float(row[1]) for row in curve]
        if not all(np.isfinite(v) and v > 0 for v in wavelengths):
            raise ValueError(f"{name} wavelengths must be finite and positive")
        if any(wavelengths[i] >= wavelengths[i + 1] for i in range(len(wavelengths) - 1)):
            raise ValueError(f"{name} wavelengths must strictly increase")
        if any(not np.isfinite(v) or v < minimum or (maximum is not None and v > maximum) for v in values):
            raise ValueError(f"{name} values fall outside allowed bounds")

    @staticmethod
    def _validate_nk_table(table: list[list[float]], name: str) -> None:
        if len(table) < 2 or any(len(row) != 3 for row in table):
            raise ValueError(f"{name} rows must be [wavelength_nm, n, k]")
        values = np.asarray(table, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} values must be finite")
        if np.any(values[:, 0] <= 0) or np.any(values[:, 1] <= 0) or np.any(values[:, 2] < 0):
            raise ValueError(f"{name} requires wavelength_nm>0, n>0, and k>=0")
        if np.any(np.diff(values[:, 0]) <= 0):
            raise ValueError(f"{name} wavelengths must strictly increase")

    def validate(self) -> None:
        numeric_geometry = [
            self.mirror_width_mm, self.mirror_height_mm, self.camera_x_mm,
            self.camera_y_mm, self.camera_height_mm, self.camera_aperture_diameter_mm, self.object_x_mm,
            self.object_y_mm, self.object_height_mm, self.object_width_mm,
            self.object_height_extent_mm, self.object_depth_mm,
            self.object_motion_min_x_mm,
            self.object_motion_max_x_mm, self.film_boundary_height_mm,
            self.ambient_n, self.substrate_n_real, self.substrate_n_imag,
            self.wavelength_start_nm, self.wavelength_end_nm, self.wavelength_step_nm,
            self.camera_distortion_k1, self.camera_distortion_k2, self.camera_distortion_k3,
            self.camera_distortion_p1, self.camera_distortion_p2,
        ]
        if not np.isfinite(numeric_geometry).all():
            raise ValueError("geometry and constant optical parameters must be finite")
        positive = {
            "mirror_width_mm": self.mirror_width_mm,
            "mirror_height_mm": self.mirror_height_mm,
            "camera_y_mm": self.camera_y_mm,
            "camera_height_mm": self.camera_height_mm,
            "object_y_mm": self.object_y_mm,
            "ambient_n": self.ambient_n,
            "substrate_n_real": self.substrate_n_real,
        }
        bad = [name for name, value in positive.items() if value <= 0]
        if bad:
            raise ValueError("Values must be positive: " + ", ".join(bad))
        if self.object_width_mm < 0 or self.object_height_extent_mm < 0 or self.object_depth_mm < 0:
            raise ValueError("object width, depth, and height extent cannot be negative")
        if self.object_y_mm - self.object_depth_mm / 2.0 <= 0:
            raise ValueError("mirror-facing cube face must stay in front of the mirror")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (self.object_surface_samples_x, self.object_surface_samples_z)):
            raise ValueError("object surface sample counts must be positive integers")
        if self.object_width_mm > 0 and self.object_surface_samples_x < 2:
            raise ValueError("object_surface_samples_x must be >= 2 for a nonzero object width")
        if self.object_height_extent_mm > 0 and self.object_surface_samples_z < 2:
            raise ValueError("object_surface_samples_z must be >= 2 for a nonzero object height extent")
        camera_imaging = [
            self.camera_focal_length_mm, self.camera_sensor_width_mm,
            self.camera_sensor_height_mm, self.camera_resolution_x_px,
            self.camera_resolution_y_px,
        ]
        supplied = [value is not None for value in camera_imaging]
        if any(supplied) and not all(supplied):
            raise ValueError("camera focal length, sensor dimensions, and resolution must be supplied together")
        if any(value != 0.0 for value in (
            self.camera_distortion_k1, self.camera_distortion_k2, self.camera_distortion_k3,
            self.camera_distortion_p1, self.camera_distortion_p2,
        )) and not all(supplied):
            raise ValueError("nonzero camera distortion requires complete camera imaging parameters")
        if all(supplied):
            optical_values = [self.camera_focal_length_mm, self.camera_sensor_width_mm, self.camera_sensor_height_mm]
            if not np.isfinite(optical_values).all() or any(value <= 0 for value in optical_values):
                raise ValueError("camera focal length and sensor dimensions must be finite and positive")
            if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
                   for value in (self.camera_resolution_x_px, self.camera_resolution_y_px)):
                raise ValueError("camera pixel resolutions must be positive integers")
        principal = [self.camera_principal_point_x_px, self.camera_principal_point_y_px]
        principal_supplied = [value is not None for value in principal]
        if any(principal_supplied) and not all(principal_supplied):
            raise ValueError("camera principal point x and y must be supplied together")
        if any(principal_supplied) and not all(supplied):
            raise ValueError("camera principal point requires complete camera imaging parameters")
        if all(principal_supplied) and not np.isfinite(principal).all():
            raise ValueError("camera principal point coordinates must be finite")
        if all(principal_supplied) and all(supplied):
            if not 0 <= self.camera_principal_point_x_px <= self.camera_resolution_x_px:
                raise ValueError("camera principal point x must lie within sensor resolution")
            if not 0 <= self.camera_principal_point_y_px <= self.camera_resolution_y_px:
                raise ValueError("camera principal point y must lie within sensor resolution")
        if self.camera_look_at_xyz_mm is not None:
            look_at = np.asarray(self.camera_look_at_xyz_mm, dtype=float)
            if look_at.shape != (3,) or not np.isfinite(look_at).all():
                raise ValueError("camera_look_at_xyz_mm must be finite [x,y,z]")
            if abs(look_at[1]) > 1e-9 or abs(look_at[0]) > self.mirror_width_mm / 2 or not 0 <= look_at[2] <= self.mirror_height_mm:
                raise ValueError("camera look-at point must lie on the mirror within its bounds")
        if isinstance(self.camera_aperture_samples, bool) or not isinstance(self.camera_aperture_samples, int) or self.camera_aperture_samples < 4:
            raise ValueError("camera_aperture_samples must be an integer >= 4")
        if self.camera_aperture_diameter_mm < 0:
            raise ValueError("camera_aperture_diameter_mm cannot be negative")
        if self.substrate_n_imag < 0:
            raise ValueError("substrate_n_imag cannot be negative")
        if not self.film_layers:
            raise ValueError("film_layers must contain at least one layer")
        for index, layer in enumerate(self.film_layers):
            if layer.get("thickness_nm", 0) <= 0:
                raise ValueError(f"film_layers[{index}] needs positive thickness_nm")
            dispersion = layer.get("dispersion")
            if dispersion is not None:
                self._validate_nk_table(dispersion, f"film_layers[{index}].dispersion")
            elif layer.get("n_real", 0) <= 0 or layer.get("n_imag", 0) < 0:
                raise ValueError(f"film_layers[{index}] needs n_real>0 and n_imag>=0")
        if self.substrate_dispersion is not None:
            self._validate_nk_table(self.substrate_dispersion, "substrate_dispersion")
        if self.rgb_inputs is not None:
            required = {"illuminant_spd", "object_reflectance", "camera_sensitivity"}
            missing = required - self.rgb_inputs.keys()
            if missing:
                raise ValueError("rgb_inputs missing: " + ", ".join(sorted(missing)))
            self._validate_curve(self.rgb_inputs["illuminant_spd"], "illuminant_spd", 0.0, None)
            self._validate_curve(self.rgb_inputs["object_reflectance"], "object_reflectance", 0.0, 1.0)
            if set(self.rgb_inputs["camera_sensitivity"]) != {"R", "G", "B"}:
                raise ValueError("camera_sensitivity must provide exactly R, G, B curves")
            for channel, curve in self.rgb_inputs["camera_sensitivity"].items():
                self._validate_curve(curve, f"camera_sensitivity.{channel}", 0.0, 1.0)
        if isinstance(self.motion_path_samples, bool) or not isinstance(self.motion_path_samples, int) or self.motion_path_samples < 2:
            raise ValueError("motion_path_samples must be an integer >= 2")
        if self.wavelength_start_nm <= 0 or self.wavelength_end_nm <= self.wavelength_start_nm:
            raise ValueError("wavelength range must satisfy 0 < wavelength_start_nm < wavelength_end_nm")
        if self.wavelength_step_nm <= 0:
            raise ValueError("wavelength_step_nm must be positive")
        if (self.motion_start_xyz_mm is None) != (self.motion_end_xyz_mm is None):
            raise ValueError("motion_start_xyz_mm and motion_end_xyz_mm must be provided together")
        if self.motion_start_xyz_mm is not None:
            start = np.asarray(self.motion_start_xyz_mm, dtype=float)
            end = np.asarray(self.motion_end_xyz_mm, dtype=float)
            if start.shape != (3,) or end.shape != (3,):
                raise ValueError("motion path endpoints must be [x_mm, y_mm, z_mm]")
            if not np.isfinite(start).all() or not np.isfinite(end).all():
                raise ValueError("motion path endpoints must contain only finite values")
            if start[1] <= 0 or end[1] <= 0:
                raise ValueError("object motion path y coordinates must stay in front of the mirror (y>0)")
            if np.linalg.norm(end - start) < 1e-9:
                raise ValueError("motion path start and end must differ")
        if not 0 <= self.film_boundary_height_mm <= self.mirror_height_mm:
            raise ValueError("film_boundary_height_mm must lie within the mirror")
        if self.object_motion_min_x_mm > self.object_motion_max_x_mm:
            raise ValueError("object_motion_min_x_mm must not exceed object_motion_max_x_mm")


def load_setup(config_path: Path) -> Setup:
    defaults = Setup()
    if not config_path.exists():
        config_path.write_text(json.dumps(asdict(defaults), indent=2), encoding="utf-8")
    data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    migrated = ("incidence_deg" in data or "object_width_mm" not in data
                or "object_height_extent_mm" not in data
                or "object_surface_samples_x" not in data or "object_surface_samples_z" not in data
                or "object_depth_mm" not in data
                or "camera_look_at_xyz_mm" not in data
                or "camera_aperture_diameter_mm" not in data
                or "camera_aperture_samples" not in data
                or "camera_focal_length_mm" not in data or "camera_sensor_width_mm" not in data
                or "camera_sensor_height_mm" not in data or "camera_resolution_x_px" not in data
                or "camera_resolution_y_px" not in data
                or "camera_principal_point_x_px" not in data
                or "camera_principal_point_y_px" not in data
                or "camera_distortion_k1" not in data or "camera_distortion_k2" not in data
                or "camera_distortion_k3" not in data or "camera_distortion_p1" not in data
                or "camera_distortion_p2" not in data
                or "motion_path_samples" not in data
                or "wavelength_start_nm" not in data or "wavelength_end_nm" not in data
                or "wavelength_step_nm" not in data
                or "substrate_dispersion" not in data or "rgb_inputs" not in data)
    data.pop("incidence_deg", None)
    if "film_layers" not in data:
        film_n = data.pop("film_n", 1.8)
        film_thickness_nm = data.pop("film_thickness_nm", 100.0)
        data["film_layers"] = [{
            "name": "spectral_layer", "n_real": film_n, "n_imag": 0.0,
            "thickness_nm": film_thickness_nm,
        }]
        migrated = True
    data.setdefault("object_width_mm", 0.0)
    data.setdefault("object_height_extent_mm", 0.0)
    data.setdefault("object_depth_mm", 0.0)
    data.setdefault("object_surface_samples_x", 5)
    data.setdefault("object_surface_samples_z", 5)
    data.setdefault("camera_look_at_xyz_mm", None)
    data.setdefault("camera_aperture_diameter_mm", 0.0)
    data.setdefault("camera_aperture_samples", 32)
    data.setdefault("camera_focal_length_mm", None)
    data.setdefault("camera_sensor_width_mm", None)
    data.setdefault("camera_sensor_height_mm", None)
    data.setdefault("camera_resolution_x_px", None)
    data.setdefault("camera_resolution_y_px", None)
    data.setdefault("camera_principal_point_x_px", None)
    data.setdefault("camera_principal_point_y_px", None)
    data.setdefault("camera_distortion_k1", 0.0)
    data.setdefault("camera_distortion_k2", 0.0)
    data.setdefault("camera_distortion_k3", 0.0)
    data.setdefault("camera_distortion_p1", 0.0)
    data.setdefault("camera_distortion_p2", 0.0)
    data.setdefault("motion_path_samples", 9)
    data.setdefault("wavelength_start_nm", 380.0)
    data.setdefault("wavelength_end_nm", 780.0)
    data.setdefault("wavelength_step_nm", 5.0)
    data.setdefault("substrate_dispersion", None)
    data.setdefault("rgb_inputs", None)
    if "motion_start_xyz_mm" not in data or "motion_end_xyz_mm" not in data:
        data["motion_start_xyz_mm"] = [data.get("object_motion_min_x_mm", -80.0), data.get("object_y_mm", 200.0), data.get("object_height_mm", 120.83333333333333)]
        data["motion_end_xyz_mm"] = [data.get("object_motion_max_x_mm", 80.0), data.get("object_y_mm", 200.0), data.get("object_height_mm", 120.83333333333333)]
        migrated = True
    setup = Setup(**data)
    setup.validate()
    if migrated:
        config_path.write_text(json.dumps(asdict(setup), indent=2), encoding="utf-8")
    return setup


def sample_motion_path(setup: Setup) -> np.ndarray:
    """Return evenly spaced xyz points including both configured endpoints."""
    return np.linspace(
        np.asarray(setup.motion_start_xyz_mm, dtype=float),
        np.asarray(setup.motion_end_xyz_mm, dtype=float),
        setup.motion_path_samples,
    )


def camera_imaging_summary(setup: Setup, rays: list[dict]) -> dict | None:
    """Describe the configured pinhole camera projection and its path coverage."""
    if setup.camera_focal_length_mm is None:
        return None
    resolution_x = setup.camera_resolution_x_px
    resolution_y = setup.camera_resolution_y_px
    sensor_width = setup.camera_sensor_width_mm
    sensor_height = setup.camera_sensor_height_mm
    focal = setup.camera_focal_length_mm
    principal_x = (setup.camera_principal_point_x_px if setup.camera_principal_point_x_px is not None
                   else resolution_x / 2.0)
    principal_y = (setup.camera_principal_point_y_px if setup.camera_principal_point_y_px is not None
                   else resolution_y / 2.0)
    left_mm = principal_x * sensor_width / resolution_x
    right_mm = (resolution_x - principal_x) * sensor_width / resolution_x
    top_mm = principal_y * sensor_height / resolution_y
    bottom_mm = (resolution_y - principal_y) * sensor_height / resolution_y
    left_fov = float(np.rad2deg(np.arctan(left_mm / focal)))
    right_fov = float(np.rad2deg(np.arctan(right_mm / focal)))
    top_fov = float(np.rad2deg(np.arctan(top_mm / focal)))
    bottom_fov = float(np.rad2deg(np.arctan(bottom_mm / focal)))
    return {
        "projection": "pinhole onto sensor; optical axis aimed at look_at_xyz_mm",
        "fov_model": "undistorted pinhole angular bounds at sensor edges",
        "look_at_xyz_mm": camera_look_at_point(setup).tolist(),
        "horizontal_fov_deg": left_fov + right_fov,
        "vertical_fov_deg": top_fov + bottom_fov,
        "left_fov_deg": left_fov,
        "right_fov_deg": right_fov,
        "top_fov_deg": top_fov,
        "bottom_fov_deg": bottom_fov,
        "focal_length_mm": setup.camera_focal_length_mm,
        "sensor_size_mm": [setup.camera_sensor_width_mm, setup.camera_sensor_height_mm],
        "resolution_px": [setup.camera_resolution_x_px, setup.camera_resolution_y_px],
        "principal_point_px": [principal_x, principal_y],
        "distortion_model": "Brown-Conrady normalized sensor coordinates (x right, y down)",
        "distortion_coefficients": {
            "k1": setup.camera_distortion_k1,
            "k2": setup.camera_distortion_k2,
            "k3": setup.camera_distortion_k3,
            "p1": setup.camera_distortion_p1,
            "p2": setup.camera_distortion_p2,
        },
        "path_samples_in_frame": sum(bool(ray["sensor_projection"]["in_frame"]) for ray in rays),
        "path_sample_count": len(rays),
    }


def camera_look_at_point(setup: Setup) -> np.ndarray:
    if setup.camera_look_at_xyz_mm is not None:
        return np.asarray(setup.camera_look_at_xyz_mm, dtype=float)
    return np.array([0.0, 0.0, setup.mirror_height_mm / 2.0])


def project_virtual_image_to_sensor(setup: Setup, object_xyz_mm: Iterable[float]) -> dict | None:
    """Project an object's virtual mirror image into a pinhole camera sensor."""
    if setup.camera_focal_length_mm is None:
        return None
    obj = np.asarray(list(object_xyz_mm), dtype=float)
    if obj.shape != (3,) or not np.isfinite(obj).all() or obj[1] <= 0:
        raise ValueError("object_xyz_mm must be finite [x,y,z] with y>0")
    camera = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm], dtype=float)
    virtual_obj = np.array([obj[0], -obj[1], obj[2]], dtype=float)
    forward = camera_look_at_point(setup) - camera
    forward /= np.linalg.norm(forward)
    world_right = np.array([1.0, 0.0, 0.0])
    right = world_right - np.dot(world_right, forward) * forward
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    delta = virtual_obj - camera
    depth = float(np.dot(delta, forward))
    if depth <= 0:
        return {"in_front_of_camera": False, "in_frame": False, "depth_mm": depth}
    image_x = setup.camera_focal_length_mm * float(np.dot(delta, right)) / depth
    image_y = setup.camera_focal_length_mm * float(np.dot(delta, up)) / depth
    x_norm = image_x / setup.camera_focal_length_mm
    y_norm = -image_y / setup.camera_focal_length_mm
    radius2 = x_norm * x_norm + y_norm * y_norm
    radial = (1.0 + setup.camera_distortion_k1 * radius2
              + setup.camera_distortion_k2 * radius2 ** 2
              + setup.camera_distortion_k3 * radius2 ** 3)
    distorted_x = (x_norm * radial + 2 * setup.camera_distortion_p1 * x_norm * y_norm
                   + setup.camera_distortion_p2 * (radius2 + 2 * x_norm * x_norm))
    distorted_y_down = (y_norm * radial + setup.camera_distortion_p1 * (radius2 + 2 * y_norm * y_norm)
                        + 2 * setup.camera_distortion_p2 * x_norm * y_norm)
    image_x = setup.camera_focal_length_mm * distorted_x
    image_y = -setup.camera_focal_length_mm * distorted_y_down
    principal_x = (setup.camera_principal_point_x_px if setup.camera_principal_point_x_px is not None
                   else setup.camera_resolution_x_px / 2.0)
    principal_y = (setup.camera_principal_point_y_px if setup.camera_principal_point_y_px is not None
                   else setup.camera_resolution_y_px / 2.0)
    px = principal_x + image_x / setup.camera_sensor_width_mm * setup.camera_resolution_x_px
    py = principal_y - image_y / setup.camera_sensor_height_mm * setup.camera_resolution_y_px
    in_frame = 0.0 <= px <= setup.camera_resolution_x_px and 0.0 <= py <= setup.camera_resolution_y_px
    return {
        "in_front_of_camera": True,
        "sensor_x_mm": float(image_x),
        "sensor_y_mm": float(image_y),
        "pixel_x": float(px),
        "pixel_y": float(py),
        "depth_mm": depth,
        "in_frame": bool(in_frame),
    }


def mirror_intersection(
    setup: Setup, object_x_mm: float | None = None, object_position_mm: Iterable[float] | None = None,
    camera_position_mm: Iterable[float] | None = None,
) -> dict:
    """Find the specular point for a 3D object position using the virtual image."""
    if object_position_mm is not None:
        object_xyz = np.asarray(list(object_position_mm), dtype=float)
        if object_xyz.shape != (3,) or not np.isfinite(object_xyz).all() or object_xyz[1] <= 0:
            raise ValueError("object_position_mm must be finite [x,y,z] with y>0")
    else:
        ox = setup.object_x_mm if object_x_mm is None else float(object_x_mm)
        object_xyz = np.array([ox, setup.object_y_mm, setup.object_height_mm], dtype=float)
        if not np.isfinite(object_xyz).all() or object_xyz[1] <= 0:
            raise ValueError("object position must be finite [x,y,z] with y>0")
    ox, oy, oz = object_xyz
    camera = (np.asarray(list(camera_position_mm), dtype=float) if camera_position_mm is not None
              else np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm]))
    if camera.shape != (3,) or camera[1] <= 0 or not np.isfinite(camera).all():
        raise ValueError("camera_position_mm must be finite [x,y,z] with y>0")
    virtual_object = np.array([ox, -oy, oz])
    direction = virtual_object - camera
    if abs(direction[1]) < 1e-12:
        raise ValueError("Camera and virtual object ray are parallel to mirror plane")
    t = -camera[1] / direction[1]
    hit = camera + t * direction
    on_mirror = 0.0 <= t <= 1.0
    within_width = abs(hit[0]) <= setup.mirror_width_mm / 2
    within_height = 0.0 <= hit[2] <= setup.mirror_height_mm
    in_film = hit[2] <= setup.film_boundary_height_mm
    incidence_deg = float(np.rad2deg(np.arctan2(
        np.hypot(camera[0] - hit[0], camera[2] - hit[2]), abs(camera[1] - hit[1])
    )))
    visible = bool(on_mirror and within_width and within_height)
    region = "miss" if not visible else ("film" if in_film else "bare_mirror")
    object_xyz_out = object_xyz.copy()
    incoming = hit - object_xyz_out
    reflected = incoming * np.array([1.0, -1.0, 1.0])
    outgoing = camera - hit
    alignment = float(np.dot(reflected, outgoing) / (np.linalg.norm(reflected) * np.linalg.norm(outgoing)))
    return {
        "object_x_mm": ox,
        "object_xyz_mm": [float(v) for v in object_xyz_out],
        "camera_xyz_mm": camera.tolist(),
        "mirror_hit_xyz_mm": [float(v) for v in hit],
        "incidence_deg": incidence_deg,
        "reflection_law_alignment": alignment,
        "within_mirror": visible,
        "region": region,
        "sensor_projection": project_virtual_image_to_sensor(setup, object_xyz_out),
    }


def mirror_facing_center(setup: Setup, cube_center_xyz_mm: Iterable[float]) -> np.ndarray:
    """Center of the cube face that looks into the mirror.

    object_y_mm is the cube center. Depth extends equally in front and behind
    that center, so the reflecting face is closer to the mirror by depth/2.
    A depth of 0 leaves the supplied point unchanged.
    """
    center = np.asarray(list(cube_center_xyz_mm), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("cube center must be finite [x,y,z]")
    face = center.copy()
    face[1] = center[1] - setup.object_depth_mm / 2.0
    if face[1] <= 0:
        raise ValueError("mirror-facing cube face must stay in front of the mirror (y>0)")
    return face


def mean_region_incidence(samples: list[dict], region: str) -> float | None:
    """Mean incidence of specular face-rays that land in one mirror zone."""
    angles = [float(sample["incidence_deg"]) for sample in samples if sample["region"] == region]
    if not angles:
        return None
    return float(np.mean(angles))


def _interval_fraction_inside(
    start: float, end: float, lower: float, upper: float, include_lower: bool = True
) -> float:
    low, high = sorted((float(start), float(end)))
    if high - low <= 1e-12:
        at_lower = abs(low - lower) <= 1e-12
        lower_ok = low > lower or (include_lower and at_lower)
        return 1.0 if lower_ok and low <= upper + 1e-12 else 0.0
    overlap = max(0.0, min(high, upper) - max(low, lower))
    return overlap / (high - low)


def object_patch_region_fractions(
    setup: Setup, object_center_xyz_mm: Iterable[float], camera_positions_mm: list[Iterable[float]] | None = None
) -> dict[str, float]:
    """Compute exact planar patch coverage by mirror zones, averaging pupil samples if provided."""
    center = np.asarray(list(object_center_xyz_mm), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or center[1] <= 0:
        raise ValueError("object_center_xyz_mm must be finite [x,y,z] with y>0")
    cameras = ([[setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm]]
               if camera_positions_mm is None else list(camera_positions_mm))
    if not cameras:
        raise ValueError("camera_positions_mm must contain at least one camera position")
    totals = {region: 0.0 for region in ("film", "bare_mirror", "miss")}
    for camera_position in cameras:
        camera = np.asarray(list(camera_position), dtype=float)
        if camera.shape != (3,) or not np.isfinite(camera).all() or camera[1] <= 0:
            raise ValueError("camera positions must be finite [x,y,z] with y>0")
        scale = camera[1] / (camera[1] + center[1])
        x_start = camera[0] + scale * (center[0] - setup.object_width_mm / 2 - camera[0])
        x_end = camera[0] + scale * (center[0] + setup.object_width_mm / 2 - camera[0])
        z_start = camera[2] + scale * (center[2] - setup.object_height_extent_mm / 2 - camera[2])
        z_end = camera[2] + scale * (center[2] + setup.object_height_extent_mm / 2 - camera[2])
        x_fraction = _interval_fraction_inside(x_start, x_end, -setup.mirror_width_mm / 2,
                                               setup.mirror_width_mm / 2)
        film_fraction_z = _interval_fraction_inside(z_start, z_end, 0.0, setup.film_boundary_height_mm)
        bare_fraction_z = _interval_fraction_inside(z_start, z_end,
                                                    setup.film_boundary_height_mm, setup.mirror_height_mm,
                                                    include_lower=False)
        totals["film"] += x_fraction * film_fraction_z
        totals["bare_mirror"] += x_fraction * bare_fraction_z
        totals["miss"] += max(0.0, 1.0 - x_fraction * (film_fraction_z + bare_fraction_z))
    sample_count = max(1, len(cameras))
    return {region: fraction / sample_count for region, fraction in totals.items()}


def trace_object_patch(setup: Setup, object_center_xyz_mm: Iterable[float]) -> list[dict]:
    """Trace representative points over a front-facing rectangular object patch."""
    center = np.asarray(list(object_center_xyz_mm), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or center[1] <= 0:
        raise ValueError("object_center_xyz_mm must be finite [x,y,z] with y>0")
    xs = ([center[0]] if setup.object_width_mm == 0 else
          center[0] + (np.arange(setup.object_surface_samples_x) + 0.5)
          * setup.object_width_mm / setup.object_surface_samples_x - setup.object_width_mm / 2)
    zs = ([center[2]] if setup.object_height_extent_mm == 0 else
          center[2] + (np.arange(setup.object_surface_samples_z) + 0.5)
          * setup.object_height_extent_mm / setup.object_surface_samples_z - setup.object_height_extent_mm / 2)
    return [mirror_intersection(setup, object_position_mm=[x, center[1], z])
            for z in zs for x in xs]


def summarize_object_patch(samples: list[dict], region_fractions: dict[str, float] | None = None) -> dict:
    total = max(1, len(samples))
    counts = {region: sum(sample["region"] == region for sample in samples)
              for region in ("film", "bare_mirror", "miss")}
    projected = [sample["sensor_projection"] for sample in samples if sample["sensor_projection"] is not None]
    return {
        "sample_count": len(samples),
        "region_fractions": (region_fractions if region_fractions is not None else
                              {key: value / total for key, value in counts.items()}),
        "sensor_projection_enabled": bool(projected),
        "sensor_in_frame_fraction": (
            sum(bool(sample["sensor_projection"]["in_frame"]) for sample in samples
                if sample["sensor_projection"] is not None) / len(projected)
            if projected else None
        ),
    }


def aperture_camera_points(setup: Setup, ring_samples: int | None = None) -> list[list[float]]:
    """Generate deterministic equal-area samples over a circular camera pupil."""
    center = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm], dtype=float)
    if setup.camera_aperture_diameter_mm == 0:
        return [center.tolist()]
    sample_count = setup.camera_aperture_samples if ring_samples is None else int(ring_samples)
    if sample_count < 4:
        raise ValueError("ring_samples must be >= 4")
    target = camera_look_at_point(setup)
    axis = target - center
    axis /= np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    basis_x = np.cross(axis, helper)
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(axis, basis_x)
    radius = setup.camera_aperture_diameter_mm / 2.0
    pupil_y_radius = radius * float(np.hypot(basis_x[1], basis_y[1]))
    if center[1] - pupil_y_radius <= 1e-12:
        raise ValueError("camera aperture disk can cross or touch the mirror plane; reduce aperture diameter")
    # A golden-angle Vogel disk gives near-uniform area coverage without
    # over-representing the pupil rim. Equal weights approximate uniform radiance.
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    points = []
    for index in range(sample_count):
        radial = radius * np.sqrt((index + 0.5) / sample_count)
        angle = index * golden_angle
        point = center + radial * (np.cos(angle) * basis_x + np.sin(angle) * basis_y)
        points.append(point.tolist())
    if any(point[1] <= 0 for point in points):
        raise ValueError("camera aperture samples cross the mirror plane; reduce aperture diameter")
    return points


def trace_aperture_bundle(setup: Setup, object_position_mm: Iterable[float]) -> list[dict]:
    """Trace a point-object ray bundle through center and sampled camera pupil."""
    return [
        mirror_intersection(setup, object_position_mm=object_position_mm, camera_position_mm=cam)
        for cam in aperture_camera_points(setup)
    ]


def average_spectra(spectra: list[list[dict]]) -> list[dict]:
    """Equal-weight average of spectra from visible pupil samples."""
    if not spectra:
        return []
    keys = [key for key in spectra[0][0] if key != "wavelength_nm"]
    result = []
    for row_index, row in enumerate(spectra[0]):
        output = {"wavelength_nm": row["wavelength_nm"]}
        for key in keys:
            output[key] = float(np.mean([spectrum[row_index][key] for spectrum in spectra]))
        result.append(output)
    return result


def aggregate_aperture_spectra(samples: list[tuple[str, list[dict]]], pupil_sample_count: int) -> list[dict]:
    """Average hypothetical coated/bare spectra and derive the pupil-weighted observed spectrum."""
    visible = [(region, rows) for region, rows in samples if region in {"film", "bare_mirror"} and rows]
    if not visible:
        return []
    averaged = average_spectra([rows for _, rows in visible])
    for row_index, row in enumerate(averaged):
        observed_sum = 0.0
        for region, rows in visible:
            key = "reflectance_film_unpolarized" if region == "film" else "reflectance_bare_mirror_unpolarized"
            observed_sum += rows[row_index][key]
        row["reflectance_observed_over_visible_pupil"] = float(observed_sum / len(visible))
        row["reflectance_observed_pupil_weighted"] = float(observed_sum / pupil_sample_count)
        row["pupil_visible_fraction"] = len(visible) / pupil_sample_count
    return averaged


def dispersion_coverage_summary(setup: Setup) -> list[dict]:
    """Report which requested wavelengths require endpoint-clamped dispersion values."""
    requested_min = setup.wavelength_start_nm
    requested_max = setup.wavelength_end_nm
    tables = []
    materials = [
        (f"film_layers[{index}].{layer.get('name', 'unnamed')}", layer.get("dispersion"))
        for index, layer in enumerate(setup.film_layers)
    ]
    materials.append(("substrate", setup.substrate_dispersion))
    for name, dispersion in materials:
        if dispersion is None:
            continue
        data_min = float(dispersion[0][0])
        data_max = float(dispersion[-1][0])
        below = requested_min < data_min
        above = requested_max > data_max
        tables.append({
            "material": name,
            "data_range_nm": [data_min, data_max],
            "requested_range_nm": [requested_min, requested_max],
            "covers_requested_range": not (below or above),
            "endpoint_clamp_below": below,
            "endpoint_clamp_above": above,
        })
    return tables


def spectral_wavelength_grid(setup: Setup) -> np.ndarray:
    """Build an increasing wavelength grid that includes both configured endpoints."""
    grid = np.arange(setup.wavelength_start_nm, setup.wavelength_end_nm, setup.wavelength_step_nm,
                    dtype=float)
    tolerance = max(1e-12, abs(setup.wavelength_end_nm) * 1e-12)
    if grid.size == 0:
        grid = np.array([setup.wavelength_start_nm], dtype=float)
    if setup.wavelength_end_nm - grid[-1] > tolerance:
        grid = np.append(grid, setup.wavelength_end_nm)
    else:
        grid[-1] = setup.wavelength_end_nm
    return grid


def tmm_spectrum(
    setup: Setup, wavelengths_nm: Iterable[float], incidence_deg: float
) -> list[dict]:
    """Calculate s/p reflectance and transmission for film-backed and bare mirrors."""
    try:
        from tmm import absorp_in_each_layer, coh_tmm
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'tmm'. Install with: python -m pip install -r requirements.txt"
        ) from exc

    n0 = complex(setup.ambient_n)
    bare_d = [np.inf, np.inf]
    layer_thicknesses = [layer["thickness_nm"] for layer in setup.film_layers]
    theta0 = np.deg2rad(incidence_deg)

    def layer_index(layer: dict, wavelength_nm: float) -> complex:
        dispersion = layer.get("dispersion")
        if dispersion:
            samples = np.asarray(dispersion, dtype=float)
            n_real = np.interp(wavelength_nm, samples[:, 0], samples[:, 1])
            n_imag = np.interp(wavelength_nm, samples[:, 0], samples[:, 2])
        else:
            n_real = layer["n_real"]
            n_imag = layer.get("n_imag", 0.0)
        return complex(n_real, n_imag)

    rows = []
    for wavelength_nm in wavelengths_nm:
        if setup.substrate_dispersion:
            substrate_table = np.asarray(setup.substrate_dispersion, dtype=float)
            substrate_n = complex(
                np.interp(wavelength_nm, substrate_table[:, 0], substrate_table[:, 1]),
                np.interp(wavelength_nm, substrate_table[:, 0], substrate_table[:, 2]),
            )
        else:
            substrate_n = complex(setup.substrate_n_real, setup.substrate_n_imag)
        bare_n = [n0, substrate_n]
        coated_n = [n0] + [layer_index(layer, float(wavelength_nm)) for layer in setup.film_layers] + [substrate_n]
        coated_d = [np.inf] + layer_thicknesses + [np.inf]
        cs = coh_tmm("s", coated_n, coated_d, float(theta0), float(wavelength_nm))
        cp = coh_tmm("p", coated_n, coated_d, float(theta0), float(wavelength_nm))
        bs = coh_tmm("s", bare_n, bare_d, float(theta0), float(wavelength_nm))
        bp = coh_tmm("p", bare_n, bare_d, float(theta0), float(wavelength_nm))
        # Front-surface reflection is the air/first-layer Fresnel coefficient.
        # Whatever remains in the stack amplitude has entered the film and
        # come back from the mirror backing, including higher-order bounces.
        n_front = coated_n[1]
        fs = coh_tmm("s", [n0, n_front], bare_d, float(theta0), float(wavelength_nm))
        fp = coh_tmm("p", [n0, n_front], bare_d, float(theta0), float(wavelength_nm))
        return_s = cs["r"] - fs["r"]
        return_p = cp["r"] - fp["r"]
        front_s = float(fs["R"])
        front_p = float(fp["R"])
        return_s_power = float(abs(return_s) ** 2)
        return_p_power = float(abs(return_p) ** 2)
        rc = 0.5 * (cs["R"] + cp["R"])
        rb = 0.5 * (bs["R"] + bp["R"])
        tc = 0.5 * (cs["T"] + cp["T"])
        front_u = 0.5 * (front_s + front_p)
        return_u = 0.5 * (return_s_power + return_p_power)
        interference_u = float(rc - front_u - return_u)
        absorbed_s = absorp_in_each_layer(cs)
        absorbed_p = absorp_in_each_layer(cp)
        film_abs_s = float(np.sum(absorbed_s[1:-1]))
        film_abs_p = float(np.sum(absorbed_p[1:-1]))
        film_abs = 0.5 * (film_abs_s + film_abs_p)
        substrate_abs = 0.5 * (float(absorbed_s[-1]) + float(absorbed_p[-1]))
        balance_s = cs["R"] + film_abs_s + absorbed_s[-1] - 1.0
        balance_p = cp["R"] + film_abs_p + absorbed_p[-1] - 1.0
        values = [cs["R"], cp["R"], bs["R"], bp["R"], cs["T"], cp["T"], film_abs_s, film_abs_p, substrate_abs]
        partials = [front_s, front_p, return_s_power, return_p_power, interference_u]
        if not all(np.isfinite(value) for value in [*values, *partials]):
            raise RuntimeError(f"Non-finite TMM result at {wavelength_nm} nm")
        if min(values) < -1e-7 or max(values[:6]) > 1.0 + 1e-7 or min(partials[:4]) < -1e-7:
            raise RuntimeError(f"TMM energy bounds violated at {wavelength_nm} nm")
        if max(abs(balance_s), abs(balance_p)) > 1e-7:
            raise RuntimeError(f"TMM layer energy balance violated at {wavelength_nm} nm")
        rows.append({
            "wavelength_nm": float(wavelength_nm),
            "reflectance_film_unpolarized": float(rc),
            "reflectance_film_s": float(cs["R"]),
            "reflectance_film_p": float(cp["R"]),
            "reflectance_film_front_unpolarized": float(front_u),
            "reflectance_film_transmit_reflect_unpolarized": float(return_u),
            "reflectance_film_interference_unpolarized": float(interference_u),
            "reflectance_bare_mirror_unpolarized": float(rb),
            "reflectance_change_film_minus_bare": float(rc - rb),
            "transmittance_into_substrate_unpolarized": float(tc),
            "absorptance_finite_film_layers_unpolarized": float(film_abs),
            "absorptance_substrate_unpolarized": float(substrate_abs),
            "energy_balance_error_s": float(abs(balance_s)),
            "energy_balance_error_p": float(abs(balance_p)),
        })
    return rows


def compose_camera_images(
    film_rows: list[dict], bare_rows: list[dict], fractions: dict[str, float]
) -> list[dict]:
    """Turn face-ray zones into the three images a spectral camera records.

    Each sample on the mirror-facing face is one specular ray. Rays that hit
    bare mirror contribute the mirror-surface image. Rays that hit the film
    carry two partial waves along that same direction: front-surface reflection,
    and the field that transmitted into the film and reflected from the backing.
    Those two waves overlap on the sensor, so the film pixels record their
    coherent sum. Intensities are weighted by the face area in each zone.
    """
    if not film_rows and not bare_rows:
        return []
    if film_rows and bare_rows and len(film_rows) != len(bare_rows):
        raise ValueError("film and bare spectra must share the wavelength grid")
    film_fraction = float(fractions.get("film", 0.0))
    bare_fraction = float(fractions.get("bare_mirror", 0.0))
    miss_fraction = float(fractions.get("miss", 0.0))
    source = film_rows or bare_rows
    rows = []
    for index, _base in enumerate(source):
        film = film_rows[index] if film_rows else None
        bare = bare_rows[index] if bare_rows else None
        row = dict(film or bare)
        if bare is not None:
            row["reflectance_bare_mirror_unpolarized"] = bare["reflectance_bare_mirror_unpolarized"]
        bare_reflectance = bare["reflectance_bare_mirror_unpolarized"] if bare is not None else 0.0
        front = film["reflectance_film_front_unpolarized"] if film is not None else 0.0
        returned = film["reflectance_film_transmit_reflect_unpolarized"] if film is not None else 0.0
        coherent = film["reflectance_film_unpolarized"] if film is not None else 0.0
        interference = film["reflectance_film_interference_unpolarized"] if film is not None else 0.0
        image_mirror = bare_fraction * bare_reflectance
        image_front = film_fraction * front
        image_return = film_fraction * returned
        image_film = film_fraction * coherent
        row["reflectance_image_mirror"] = float(image_mirror)
        row["reflectance_image_film_reflection"] = float(image_front)
        row["reflectance_image_film_transmit_reflect"] = float(image_return)
        row["reflectance_image_film_coherent"] = float(image_film)
        row["reflectance_image_interference"] = float(film_fraction * interference)
        row["reflectance_camera_spectrum"] = float(image_mirror + image_film)
        row["reflectance_observed_pupil_weighted"] = row["reflectance_camera_spectrum"]
        row["image_area_film"] = film_fraction
        row["image_area_bare_mirror"] = bare_fraction
        row["image_area_miss"] = miss_fraction
        rows.append(row)
    return rows


def rgb_response(
    rows: list[dict], inputs: dict, observed_region: str,
    region_fractions: dict[str, float] | None = None,
) -> dict:
    """Return RGB integrals and pupil-weighted response of the hit mirror regions."""
    wavelengths = np.asarray([row["wavelength_nm"] for row in rows], dtype=float)

    def sample(curve: list) -> np.ndarray:
        values = np.asarray(curve, dtype=float)
        return np.interp(wavelengths, values[:, 0], values[:, 1], left=0.0, right=0.0)

    incident = sample(inputs["illuminant_spd"]) * sample(inputs["object_reflectance"])
    sensor = {channel: sample(curve) for channel, curve in inputs["camera_sensitivity"].items()}
    result = {"film": {}, "bare_mirror": {}}
    for material, field_name in (
        ("film", "reflectance_film_unpolarized"),
        ("bare_mirror", "reflectance_bare_mirror_unpolarized"),
    ):
        reflectance = np.asarray([row[field_name] for row in rows], dtype=float)
        for channel, response in sensor.items():
            integrand = incident * reflectance * response
            result[material][channel] = float(np.sum((integrand[1:] + integrand[:-1]) * np.diff(wavelengths) / 2.0))
    observed_field = "reflectance_observed_pupil_weighted" if "reflectance_observed_pupil_weighted" in rows[0] else None
    if observed_field:
        observed_reflectance = np.asarray([row[observed_field] for row in rows], dtype=float)
        result["observed"] = {}
        for channel, response in sensor.items():
            integrand = incident * observed_reflectance * response
            result["observed"][channel] = float(
                np.sum((integrand[1:] + integrand[:-1]) * np.diff(wavelengths) / 2.0)
            )
    max_response = max((value for values in result.values() if isinstance(values, dict)
                        for value in values.values()), default=0.0)
    if max_response > 0:
        result["normalization"] = "shared max across film/bare/observed channels; relative linear response"
        for key, values in list(result.items()):
            if isinstance(values, dict):
                result[key] = {channel: value / max_response for channel, value in values.items()}
    else:
        result["normalization"] = "all-zero response"
    result["observed_region"] = observed_region
    if "observed" not in result:
        if region_fractions is None:
            result["observed"] = result["film"] if observed_region == "film" else result["bare_mirror"]
        else:
            visible_fraction = region_fractions.get("film", 0.0) + region_fractions.get("bare_mirror", 0.0)
            if visible_fraction > 0:
                result["observed"] = {
                    channel: (
                        region_fractions.get("film", 0.0) * result["film"][channel]
                        + region_fractions.get("bare_mirror", 0.0) * result["bare_mirror"][channel]
                    ) / visible_fraction
                    for channel in ("R", "G", "B")
                }
            else:
                result["observed"] = None
            result["region_fractions"] = region_fractions
    result["meaning"] = "Relative linear RGB sensor-channel integrals; observed channels follow pupil-weighted hit regions. Not display RGB or color appearance."
    return result


def set_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 180,
    })


def _draw_cube_wireframe(ax, center, size) -> None:
    """Draw the 12 edges of a cube. Size is full width, depth, and height."""
    hx, hy, hz = [max(float(value), 0.0) / 2.0 for value in size]
    if hx == 0.0 and hy == 0.0 and hz == 0.0:
        return
    cx, cy, cz = [float(value) for value in center]
    corners = [(cx + sx * hx, cy + sy * hy, cz + sz * hz)
               for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    labeled = False
    for index, start in enumerate(corners):
        for end in corners[index + 1:]:
            if sum(abs(start[axis] - end[axis]) > 1e-9 for axis in range(3)) != 1:
                continue
            ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                    color="#ff9c3d", lw=1.2, label="Cube" if not labeled else None)
            labeled = True


def plot_geometry(setup: Setup, rays: list[dict], output_path: Path) -> None:
    set_plot_style()
    fig = plt.figure(figsize=(18, 6.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    side = fig.add_subplot(grid[0, 0])
    front = fig.add_subplot(grid[0, 1])
    spatial = fig.add_subplot(grid[0, 2], projection="3d")

    # Side view in y-z coordinates; the object-to-mirror and mirror-to-camera
    # segments are one reflected path, with the object’s virtual image dashed.
    side.fill_betweenx([0, setup.film_boundary_height_mm], 0, 8,
                       color="#58b7d1", alpha=0.7, label="Thin-film region")
    side.fill_betweenx([setup.film_boundary_height_mm, setup.mirror_height_mm], 0, 8,
                       color="#8c9299", alpha=0.65, label="Bare mirror")
    side.plot([0, 0], [0, setup.mirror_height_mm], color="#28323c", lw=2)
    side.axhline(0, color="#7a5638", lw=2, label="Tabletop")
    reference_xyz = np.array([setup.object_x_mm, setup.object_y_mm, setup.object_height_mm])
    ray = min(rays, key=lambda item: np.linalg.norm(np.asarray(item["object_xyz_mm"]) - reference_xyz))
    hit_y, hit_z = 0.0, ray["mirror_hit_xyz_mm"][2]
    obj_xyz = ray["object_xyz_mm"]
    obj_y, obj_z = obj_xyz[1], obj_xyz[2]
    cam_y, cam_z = setup.camera_y_mm, setup.camera_height_mm
    side.plot([obj_y, hit_y, cam_y], [obj_z, hit_z, cam_z], "--", color="#d94b3d", lw=2,
              label="Face → mirror → camera")
    cube_center = np.asarray(ray.get("cube_center_xyz_mm", obj_xyz), dtype=float)
    has_extent = setup.object_depth_mm > 0 or setup.object_height_extent_mm > 0
    if has_extent:
        side.add_patch(plt.Rectangle(
            (cube_center[1] - setup.object_depth_mm / 2.0,
             cube_center[2] - setup.object_height_extent_mm / 2.0),
            setup.object_depth_mm, setup.object_height_extent_mm,
            fill=False, ec="#ff9c3d", lw=1.6, zorder=4, label="Cube",
        ))
    side.scatter([obj_y], [obj_z], s=36, marker="o", color="#ff9c3d", zorder=5,
                 label=None if has_extent else "Object")
    side.scatter([cam_y], [cam_z], s=100, marker="^", color="#3d68b2", zorder=5, label="Camera")
    for aperture_ray in ray.get("aperture_bundle", []):
        hit = aperture_ray["mirror_hit_xyz_mm"]
        color = {"film": "#157a8a", "bare_mirror": "#626a73", "miss": "#222222"}[aperture_ray["region"]]
        side.scatter([0], [hit[2]], s=18, color=color, alpha=0.65, zorder=7)
    face_fractions = (ray.get("object_patch_summary") or {}).get("region_fractions")
    if face_fractions and (setup.object_width_mm > 0 or setup.object_height_extent_mm > 0):
        coverage = f"face film {face_fractions['film']:.0%} / bare {face_fractions['bare_mirror']:.0%}"
    else:
        coverage = (f"pupil film {ray['aperture_region_fractions']['film']:.0%} / "
                    f"bare {ray['aperture_region_fractions']['bare_mirror']:.0%}")
    side.annotate(coverage,
                  (0, hit_z), xytext=(45, hit_z - 35), arrowprops={"arrowstyle": "->"}, fontsize=8)
    side.annotate(f"mirror hit z={hit_z:.1f} mm\nθ={ray['incidence_deg']:.1f}°",
                  (hit_y, hit_z), xytext=(45, hit_z + 25), arrowprops={"arrowstyle": "->"})
    side.set(xlabel="Distance from mirror, y (mm)", ylabel="Height above table, z (mm)",
             title="Side view: elevated camera and reflected ray")
    side.set_xlim(min(-60, obj_y - 50), cam_y + 100)
    side.set_ylim(-15, max(setup.mirror_height_mm, cam_z) + 70)
    side.grid(alpha=0.25)
    side.legend(loc="upper right", fontsize=8)

    # Front view of mirror, with the specular point swept by object x motion.
    front.add_patch(plt.Rectangle((-setup.mirror_width_mm / 2, 0), setup.mirror_width_mm,
                                  setup.film_boundary_height_mm, color="#58b7d1", alpha=0.65,
                                  label="Thin-film region"))
    front.add_patch(plt.Rectangle((-setup.mirror_width_mm / 2, setup.film_boundary_height_mm),
                                  setup.mirror_width_mm,
                                  setup.mirror_height_mm - setup.film_boundary_height_mm,
                                  color="#8c9299", alpha=0.55, label="Bare mirror"))
    front.plot([-setup.mirror_width_mm / 2, setup.mirror_width_mm / 2,
                setup.mirror_width_mm / 2, -setup.mirror_width_mm / 2,
                -setup.mirror_width_mm / 2], [0, 0, setup.mirror_height_mm,
                setup.mirror_height_mm, 0], color="#28323c", lw=1.5)
    inside = [r for r in rays if r["within_mirror"]]
    outside = [r for r in rays if not r["within_mirror"]]
    if inside:
        front.plot([r["mirror_hit_xyz_mm"][0] for r in inside],
                   [r["mirror_hit_xyz_mm"][2] for r in inside], "o-", color="#d94b3d",
                   ms=4, label="Moving-object ray hits")
    if outside:
        front.scatter([r["mirror_hit_xyz_mm"][0] for r in outside],
                      [r["mirror_hit_xyz_mm"][2] for r in outside], marker="x",
                      color="#222222", label="Ray misses mirror")
    half_width = setup.object_width_mm / 2.0
    half_height = setup.object_height_extent_mm / 2.0
    if half_width > 0 or half_height > 0:
        face = ray["object_xyz_mm"]
        footprint = []
        for sign_x, sign_z in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
            corner = mirror_intersection(setup, object_position_mm=[
                face[0] + sign_x * half_width, face[1], face[2] + sign_z * half_height,
            ])
            footprint.append(corner["mirror_hit_xyz_mm"])
        front.plot([point[0] for point in footprint], [point[2] for point in footprint],
                   color="#ff9c3d", lw=1.5, label="Cube-face footprint")
    front.set(xlabel="Mirror width, x (mm)", ylabel="Height above table, z (mm)",
              title="Front view: film boundary and hit points")
    front.set_xlim(-setup.mirror_width_mm / 2 - 25, setup.mirror_width_mm / 2 + 25)
    front.set_ylim(-15, setup.mirror_height_mm + 15)
    front.set_aspect("equal", adjustable="box")
    front.grid(alpha=0.2)
    front.legend(loc="upper right", fontsize=8)

    # Spatial view: actual xyz coordinates, mirror coating, tabletop, path and rays.
    half_w = setup.mirror_width_mm / 2
    xx = np.array([-half_w, half_w])
    zz_film = np.array([0.0, setup.film_boundary_height_mm])
    zz_bare = np.array([setup.film_boundary_height_mm, setup.mirror_height_mm])
    Xf, Zf = np.meshgrid(xx, zz_film)
    Xb, Zb = np.meshgrid(xx, zz_bare)
    spatial.plot_surface(Xf, np.zeros_like(Xf), Zf, color="#58b7d1", alpha=0.68, shade=False)
    spatial.plot_surface(Xb, np.zeros_like(Xb), Zb, color="#8c9299", alpha=0.5, shade=False)
    table_x = np.linspace(-half_w, half_w, 2)
    table_y = np.linspace(0, max(setup.camera_y_mm, max(r["object_xyz_mm"][1] for r in rays)) * 1.1, 2)
    Xt, Yt = np.meshgrid(table_x, table_y)
    spatial.plot_surface(Xt, Yt, np.zeros_like(Xt), color="#d8c6aa", alpha=0.16, shade=False)
    path_xyz = np.asarray([ray.get("cube_center_xyz_mm", ray["object_xyz_mm"]) for ray in rays])
    spatial.plot(path_xyz[:, 0], path_xyz[:, 1], path_xyz[:, 2], color="#f08a24", lw=2.2, marker="o", ms=3, label="Cube path")
    _draw_cube_wireframe(
        spatial, ray.get("cube_center_xyz_mm", obj_xyz),
        (setup.object_width_mm, setup.object_depth_mm, setup.object_height_extent_mm),
    )
    camera_xyz = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm])
    spatial.scatter(*camera_xyz, color="#3d68b2", marker="^", s=65, label="Camera")
    visible = [ray for ray in rays if ray["within_mirror"]]
    if visible:
        hop = max(1, len(visible) // 4)
        ray_subset = visible[::hop]
        if visible[-1] not in ray_subset:
            ray_subset.append(visible[-1])
        for index, sample in enumerate(ray_subset):
            obj = np.asarray(sample["object_xyz_mm"])
            hit = np.asarray(sample["mirror_hit_xyz_mm"])
            spatial.plot([obj[0], hit[0], camera_xyz[0]],
                         [obj[1], hit[1], camera_xyz[1]],
                         [obj[2], hit[2], camera_xyz[2]],
                         color="#d94b3d", alpha=0.72, lw=1.3,
                         label="Object → mirror → camera" if index == 0 else None)
    spatial.set_xlabel("x (mm)", labelpad=2)
    spatial.set_ylabel("y from mirror (mm)", labelpad=2)
    spatial.set_zlabel("z above table (mm)", labelpad=2)
    spatial.set_title("3D system view")
    spatial.set_xlim(-half_w * 1.15, half_w * 1.15)
    spatial.set_ylim(0, max(table_y))
    spatial.set_zlim(0, max(setup.mirror_height_mm, setup.camera_height_mm) * 1.12)
    spatial.view_init(elev=22, azim=-58)
    spatial.legend(loc="upper left", fontsize=7)

    fig.suptitle("On-axis camera, cube, and partial-film mirror", fontsize=14)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_spectrum(
    spectra: dict[int, list[dict]], rays: list[dict], output_path: Path
) -> None:
    set_plot_style()
    fig, (ax, delta_ax) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True)
    colors = ["#3c78a8", "#e1812c", "#55a868"]
    if not any(spectra.values()):
        message = "No visible mirror reflection along the configured path; spectrum not computed."
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, wrap=True)
        ax.set_axis_off()
        delta_ax.set_axis_off()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return
    first_rows = next(rows for rows in spectra.values() if rows)
    wl = [row["wavelength_nm"] for row in first_rows]
    image_mode = "reflectance_image_mirror" in first_rows[0]
    delta_ax.axhline(0, color="#555555", lw=0.8)
    image_styles = (
        ("reflectance_image_mirror", "#626a73", "Bare-mirror image"),
        ("reflectance_image_film_reflection", "#157a8a", "Film front reflection"),
        ("reflectance_image_film_transmit_reflect", "#d94b3d", "Film transmit-then-reflect"),
        ("reflectance_camera_spectrum", "#3d68b2", "Camera spectrum"),
    )
    for (path_index, rows), color in zip(spectra.items(), colors):
        sample_index = int(path_index)
        ray = rays[sample_index]
        angle = ray["incidence_deg"]
        xyz = ray.get("cube_center_xyz_mm", ray["object_xyz_mm"])
        sample_label = f"p{sample_index + 1} ({xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f}) mm, θ={angle:.1f}°"
        if image_mode:
            for key, image_color, name in image_styles:
                ax.plot(wl, [r[key] for r in rows], color=image_color, linewidth=2.2,
                        label=f"{name} {sample_label}")
            delta_ax.plot(wl, [r["reflectance_image_interference"] for r in rows], color=color)
        else:
            ax.plot(wl, [r["reflectance_observed_pupil_weighted"] for r in rows], color=color, linewidth=2.8,
                    label=f"Observed {sample_label}")
            ax.plot(wl, [r["reflectance_film_unpolarized"] for r in rows], color=color, linestyle=":", alpha=0.8,
                    label=f"Film comparison {sample_label}")
            ax.plot(wl, [r["reflectance_bare_mirror_unpolarized"] for r in rows], color=color,
                    linestyle="--", alpha=0.65, label=f"Bare comparison {sample_label}")
            delta_ax.plot(wl, [r["reflectance_change_film_minus_bare"] for r in rows], color=color)
    ax.set_ylabel("Area-weighted reflectance" if image_mode else "Reflectance")
    ax.set_title("Camera wavelength record of the three images" if image_mode
                 else "TMM spectrum: coated mirror vs bare mirror")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    delta_ax.set(xlabel="Wavelength (nm)",
                 ylabel="Film-image interference" if image_mode else "ΔR (film − bare)")
    delta_ax.grid(alpha=0.25)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)



def plot_energy_budget(
    setup: Setup, rays: list[dict], spectra: dict[int, list[dict]], output_path: Path
) -> None:
    """Plot the passive stack energy partition for the path sample nearest the reference object."""
    candidates = [ray for ray in rays if spectra.get(ray["path_sample_index"])]
    if not candidates:
        fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
        ax.text(0.5, 0.5, "No visible mirror reflection; energy spectrum not computed.",
                ha="center", va="center", transform=ax.transAxes, wrap=True)
        ax.set_axis_off()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return
    reference = np.array([setup.object_x_mm, setup.object_y_mm, setup.object_height_mm], dtype=float)
    ray = min(candidates, key=lambda sample: np.linalg.norm(
        np.asarray(sample.get("cube_center_xyz_mm", sample["object_xyz_mm"])) - reference))
    rows = spectra[ray["path_sample_index"]]
    wavelengths = [row["wavelength_nm"] for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    plotted = [
        ([row["reflectance_film_unpolarized"] for row in rows], "Coherent film reflectance", "#d94b3d", 2.2),
        ([row["absorptance_finite_film_layers_unpolarized"] for row in rows], "Finite-film absorption", "#58b7d1", 2.0),
        ([row["transmittance_into_substrate_unpolarized"] for row in rows], "Power entering substrate", "#3274aa", 2.0),
    ]
    if "reflectance_film_front_unpolarized" in rows[0]:
        plotted.extend([
            ([row["reflectance_film_front_unpolarized"] for row in rows], "Film front-surface reflection", "#157a8a", 1.8),
            ([row["reflectance_film_transmit_reflect_unpolarized"] for row in rows], "Film transmit-then-reflect", "#c47b2b", 1.8),
            ([row["reflectance_film_interference_unpolarized"] for row in rows], "Interference cross term", "#7a4e8a", 1.6),
        ])
    for values, label, color, width in plotted:
        ax.plot(wavelengths, values, label=label, color=color, linewidth=width)
    lower = min(0.0, min(min(values) for values, *_rest in plotted))
    incidence = ray.get("film_incidence_deg") or ray["incidence_deg"]
    ax.set(xlabel="Wavelength (nm)", ylabel="Incident power fraction", ylim=(lower - 0.05, 1.02),
           title=f"Film return paths (incidence {incidence:.1f}°)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)



def write_interactive_viewer(
    setup: Setup, rays: list[dict], spectra: dict[float, list[dict]], rgb_values: dict, output_path: Path
) -> None:
    payload = json.dumps({
        "setup": asdict(setup),
        "rays": rays,
        "spectra": {str(x): rows for x, rows in spectra.items()},
        "rgb": {str(x): value for x, value in rgb_values.items()},
    }, ensure_ascii=False).replace("</", "<\\/")
    template = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>分区镜面光学系统交互查看器</title>
<style>
:root{color-scheme:light;--ink:#17212b;--muted:#607080;--line:#d9e1e8;--bg:#f4f7fa;--blue:#3274aa;--red:#d94b3d;--teal:#58b7d1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
header{padding:22px max(22px,calc((100vw - 1260px)/2));background:#152637;color:white}header h1{margin:0;font-size:23px}header p{margin:7px 0 0;color:#c8d5df}
main{max-width:1260px;margin:20px auto;padding:0 18px 28px}.toolbar,.grid{display:grid;gap:16px}.toolbar{grid-template-columns:minmax(240px,1fr) auto;align-items:center;background:white;border:1px solid var(--line);border-radius:12px;padding:15px 18px;margin-bottom:16px}.sliderline{display:flex;gap:14px;align-items:center}.sliderline input{width:100%}output{font-weight:700;white-space:nowrap;color:var(--blue)}.stats{color:var(--muted);text-align:right}.grid{grid-template-columns:1fr 1fr}.card{background:white;border:1px solid var(--line);border-radius:12px;padding:15px;box-shadow:0 3px 10px #1526370b}.card h2{font-size:17px;margin:0 0 8px}.card p{color:var(--muted);margin:0 0 8px;font-size:13px}.wide{grid-column:1/-1}canvas{display:block;width:100%;height:auto;border-radius:8px;background:#fff}.note{margin-top:16px;padding:12px 14px;background:#fff8e8;border:1px solid #eed9a8;border-radius:9px;color:#664d16;font-size:13px}
@media(max-width:760px){.grid{grid-template-columns:1fr}.wide{grid-column:auto}.toolbar{grid-template-columns:1fr}.stats{text-align:left}}
</style></head><body>
<header><h1>分区镜面光学系统｜交互查看器</h1><p>相机在镜子正前方。20 mm 立方体经镜面分成三条强度不同的回光：裸镜反射、高分子膜前表面反射、透进膜堆后再反射。滑块沿轨迹查看，曲线是相机采集的波长信息。</p></header>
<main><section class="toolbar"><div><div class="sliderline"><label for="motion">物体路径位置</label><input id="motion" type="range" min="0" value="4" step="1"><output id="xvalue"></output></div><div id="status" class="stats"></div><div id="rgb" class="stats"></div></div><div class="stats" id="setup"></div></section>
<div class="grid"><section class="card"><h2>侧视光路</h2><p>相机在镜面中线。橙框是立方体，红线从朝镜的那一面反射到相机。膜上的两条回光沿同一条射线离开。</p><canvas id="side" width="850" height="490"></canvas></section>
<section class="card"><h2>镜面正视与反射点轨迹</h2><p>蓝色为高分子高反射膜，灰色为裸镜；小点是立方体朝镜面的采样射线。</p><canvas id="front" width="850" height="490"></canvas></section><section class="card wide"><h2>传感器画幅投影</h2><p>蓝点为画幅内的虚像位置，红叉为画幅外的位置；高亮点对应当前路径位置。</p><canvas id="sensor" width="1100" height="490"></canvas></section>
<section class="card wide"><h2>相机采集的三条像</h2><p>纵轴按朝镜面的面积加权。裸镜像在膜界上方；膜区里前表面反射和透射再反射重叠，相干相加后才是膜像素的光谱。</p><canvas id="spectrum" width="1100" height="460"></canvas></section><section class="card wide"><h2>高分子膜的回光分解</h2><p>PEI/PDMS 四分之一波堆在设计波长附近形成高反射带。干涉项可以为负，三条分波强度不能直接相加。</p><canvas id="energy" width="1100" height="420"></canvas></section></div>
<div class="note">高反射膜是聚醚酰亚胺（PEI）和聚二甲基硅氧烷（PDMS，10:1）交替的 10 层四分之一波堆，光学常数来自 Zhang 等，Appl. Opt. 59, 2337 (2020)，经 refractiveindex.info 以 CC0 发布。厚度按 560 nm、本相机入射角设计，不是实测镀膜。金属镜基底的 n、k 仍是占位值。进入金属的功率被吸收，不会再回到相机。</div></main>
<script>
const D=__MODEL_DATA__, colors={red:'#d94b3d',blue:'#3274aa',teal:'#58b7d1',gray:'#8c9299',ink:'#27333f',grid:'#e7edf2'};
const slider=document.getElementById('motion');slider.max=D.rays.length-1;slider.value=D.rays.reduce((best,r,i)=>{let p=r.object_xyz_mm,t=[D.setup.object_x_mm,D.setup.object_y_mm,D.setup.object_height_mm],b=D.rays[best].object_xyz_mm;return Math.hypot(p[0]-t[0],p[1]-t[1],p[2]-t[2])<Math.hypot(b[0]-t[0],b[1]-t[1],b[2]-t[2])?i:best},0);
const fmt=(x,n=1)=>Number(x).toFixed(n), rayNow=()=>D.rays[Number(slider.value)];
function axes(ctx,w,h,pad,x0,x1,y0,y1,xlab,ylab){ctx.strokeStyle=colors.grid;ctx.lineWidth=1;ctx.fillStyle='#607080';ctx.font='12px sans-serif';
 for(let i=0;i<=5;i++){let x=pad.l+(w-pad.l-pad.r)*i/5;ctx.beginPath();ctx.moveTo(x,pad.t);ctx.lineTo(x,h-pad.b);ctx.stroke();ctx.fillText(fmt(x0+(x1-x0)*i/5,0),x-12,h-pad.b+20)}
 for(let i=0;i<=5;i++){let y=pad.t+(h-pad.t-pad.b)*i/5;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText(fmt(y1-(y1-y0)*i/5,0),4,y+4)}
 ctx.fillStyle=colors.ink;ctx.fillText(xlab,(w-ctx.measureText(xlab).width)/2,h-8);ctx.save();ctx.translate(14,(h+ctx.measureText(ylab).width)/2);ctx.rotate(-Math.PI/2);ctx.fillText(ylab,0,0);ctx.restore();}
function prep(id){let c=document.getElementById(id),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);return [x,c.width,c.height]}
function drawSide(r){let [c,w,h]=prep('side'),s=D.setup,p={l:58,r:20,t:24,b:50},xmin=-70,xmax=s.camera_y_mm+80,zmin=-10,zmax=Math.max(s.mirror_height_mm,s.camera_height_mm)+50;
 const X=y=>p.l+(y-xmin)/(xmax-xmin)*(w-p.l-p.r),Y=z=>h-p.b-(z-zmin)/(zmax-zmin)*(h-p.t-p.b);
 axes(c,w,h,p,xmin,xmax,zmin,zmax,'距离镜面 y (mm)','桌面高度 z (mm)');
 c.fillStyle=colors.teal;c.fillRect(X(-5),Y(s.film_boundary_height_mm),X(7)-X(-5),Y(0)-Y(s.film_boundary_height_mm));c.fillStyle=colors.gray;c.fillRect(X(-5),Y(s.mirror_height_mm),X(7)-X(-5),Y(s.film_boundary_height_mm)-Y(s.mirror_height_mm));
 c.strokeStyle=colors.ink;c.lineWidth=3;c.beginPath();c.moveTo(X(0),Y(0));c.lineTo(X(0),Y(s.mirror_height_mm));c.stroke();c.strokeStyle='#987453';c.lineWidth=2;c.beginPath();c.moveTo(X(xmin),Y(0));c.lineTo(X(xmax),Y(0));c.stroke();
 const cube=r.cube_center_xyz_mm||r.object_xyz_mm, depth=s.object_depth_mm||0, hz=s.object_height_extent_mm||0;
 if(depth>0||hz>0){c.strokeStyle='#ff9c3d';c.lineWidth=2;c.strokeRect(X(cube[1]-depth/2),Y(cube[2]+hz/2),X(cube[1]+depth/2)-X(cube[1]-depth/2),Y(cube[2]-hz/2)-Y(cube[2]+hz/2));}
 let obj=r.object_xyz_mm,cam=r.camera_xyz_mm,hit=r.mirror_hit_xyz_mm;c.setLineDash([7,5]);c.strokeStyle=colors.red;c.lineWidth=2.4;c.beginPath();c.moveTo(X(obj[1]),Y(obj[2]));c.lineTo(X(0),Y(hit[2]));c.lineTo(X(cam[1]),Y(cam[2]));c.stroke();c.setLineDash([]);
 c.fillStyle='#ff9c3d';c.beginPath();c.arc(X(obj[1]),Y(obj[2]),7,0,Math.PI*2);c.fill();c.fillStyle=colors.blue;c.beginPath();c.moveTo(X(cam[1]),Y(cam[2])-9);c.lineTo(X(cam[1])-8,Y(cam[2])+7);c.lineTo(X(cam[1])+8,Y(cam[2])+7);c.closePath();c.fill();c.fillStyle='#111';c.beginPath();c.arc(X(0),Y(hit[2]),5,0,Math.PI*2);c.fill();
 c.fillStyle=colors.ink;c.fillText('相机',X(cam[1])+9,Y(cam[2])-8);c.fillText('物体',X(obj[1])+9,Y(obj[2])-8);c.fillText(`交点 z=${fmt(hit[2])} mm`,X(0)+12,Y(hit[2])-8);}
function drawFront(r){let[c,w,h]=prep('front'),s=D.setup,p={l:62,r:20,t:24,b:50},xmin=-s.mirror_width_mm/2-20,xmax=s.mirror_width_mm/2+20,zmin=-15,zmax=s.mirror_height_mm+15;
 const X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r),Y=z=>h-p.b-(z-zmin)/(zmax-zmin)*(h-p.t-p.b);axes(c,w,h,p,xmin,xmax,zmin,zmax,'镜宽 x (mm)','高度 z (mm)');
 c.fillStyle=colors.teal;c.fillRect(X(-s.mirror_width_mm/2),Y(s.film_boundary_height_mm),X(s.mirror_width_mm/2)-X(-s.mirror_width_mm/2),Y(0)-Y(s.film_boundary_height_mm));c.fillStyle=colors.gray;c.fillRect(X(-s.mirror_width_mm/2),Y(s.mirror_height_mm),X(s.mirror_width_mm/2)-X(-s.mirror_width_mm/2),Y(s.film_boundary_height_mm)-Y(s.mirror_height_mm));
 for(const sample of (r.object_patch_samples||[])){let q=sample.mirror_hit_xyz_mm;c.beginPath();c.arc(X(q[0]),Y(q[2]),4,0,Math.PI*2);c.fillStyle=sample.region==='film'?colors.blue:sample.region==='bare_mirror'?colors.gray:'#111';c.fill();c.lineWidth=1;c.strokeStyle='#fff';c.stroke()}
  c.strokeStyle=colors.ink;c.lineWidth=2;c.strokeRect(X(-s.mirror_width_mm/2),Y(s.mirror_height_mm),X(s.mirror_width_mm/2)-X(-s.mirror_width_mm/2),Y(0)-Y(s.mirror_height_mm));c.strokeStyle=colors.red;c.lineWidth=2;c.beginPath();D.rays.filter(a=>a.within_mirror).forEach((a,i)=>{let q=a.mirror_hit_xyz_mm;i?c.lineTo(X(q[0]),Y(q[2])):c.moveTo(X(q[0]),Y(q[2]))});c.stroke();
 for(const a of D.rays){let q=a.mirror_hit_xyz_mm;c.fillStyle=a.within_mirror?colors.red:'#222';c.beginPath();if(!a.within_mirror){c.moveTo(X(q[0])-5,Y(q[2])-5);c.lineTo(X(q[0])+5,Y(q[2])+5);c.moveTo(X(q[0])+5,Y(q[2])-5);c.lineTo(X(q[0])-5,Y(q[2])+5);c.strokeStyle='#222';c.stroke()}else{c.arc(X(q[0]),Y(q[2]),a===r?7:3.5,0,Math.PI*2);c.fill()}}
}
function drawSensor(){let[c,w,h]=prep('sensor'),s=D.setup,projections=D.rays.map(a=>a.sensor_projection);if(!projections.some(Boolean)){c.fillStyle=colors.ink;c.font='18px sans-serif';c.fillText('未配置相机成像内参；传感器像素投影未计算。',60,80);return}let valid=projections.filter(Boolean),xs=valid.map(p=>p.pixel_x),ys=valid.map(p=>p.pixel_y),xmin=Math.min(0,...xs),xmax=Math.max(s.camera_resolution_x_px,...xs),ymin=Math.min(0,...ys),ymax=Math.max(s.camera_resolution_y_px,...ys);if(xmin===xmax)xmax=xmin+1;if(ymin===ymax)ymax=ymin+1;let p={l:74,r:24,t:28,b:54},X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r),Y=y=>p.t+(y-ymin)/(ymax-ymin)*(h-p.t-p.b);
  c.strokeStyle=colors.grid;c.fillStyle='#607080';c.font='12px sans-serif';for(let i=0;i<=5;i++){let xv=xmin+(xmax-xmin)*i/5,yv=ymin+(ymax-ymin)*i/5,gx=X(xv),gy=Y(yv);c.beginPath();c.moveTo(gx,p.t);c.lineTo(gx,h-p.b);c.stroke();c.fillText(fmt(xv,0),gx-12,h-p.b+20);c.beginPath();c.moveTo(p.l,gy);c.lineTo(w-p.r,gy);c.stroke();c.fillText(fmt(yv,0),4,gy+4)}c.fillStyle=colors.ink;c.fillText('像素 x',w/2,h-8);c.save();c.translate(14,h/2);c.rotate(-Math.PI/2);c.fillText('像素 y',0,0);c.restore();
  c.strokeStyle=colors.ink;c.lineWidth=2;c.strokeRect(X(0),Y(0),X(s.camera_resolution_x_px)-X(0),Y(s.camera_resolution_y_px)-Y(0));c.beginPath();let started=false;projections.forEach(q=>{if(!q)return;if(started)c.lineTo(X(q.pixel_x),Y(q.pixel_y));else{c.moveTo(X(q.pixel_x),Y(q.pixel_y));started=true}});c.strokeStyle='#9aa6b2';c.lineWidth=1.5;c.stroke();projections.forEach((q,i)=>{if(!q)return;c.strokeStyle=q.in_frame?colors.blue:colors.red;c.fillStyle=q.in_frame?colors.blue:colors.red;if(i===Number(slider.value)){c.beginPath();c.arc(X(q.pixel_x),Y(q.pixel_y),7,0,Math.PI*2);c.fill()}else if(q.in_frame){c.beginPath();c.arc(X(q.pixel_x),Y(q.pixel_y),4,0,Math.PI*2);c.fill()}else{let xx=X(q.pixel_x),yy=Y(q.pixel_y);c.beginPath();c.moveTo(xx-5,yy-5);c.lineTo(xx+5,yy+5);c.moveTo(xx+5,yy-5);c.lineTo(xx-5,yy+5);c.stroke()}});c.fillStyle=colors.ink;c.fillText(`有效画幅 ${s.camera_resolution_x_px} × ${s.camera_resolution_y_px} px · 蓝=画幅内，红=画幅外`,p.l,18)
 }
 function drawSpectrum(r){let[c,w,h]=prep('spectrum'),rows=D.spectra[String(Number(slider.value))];if(!rows||!rows.length){c.fillStyle=colors.ink;c.font='18px sans-serif';c.fillText('该位置的反射光线未命中镜面，无可见反射光谱。',60,80);return}let p={l:68,r:22,t:36,b:45},wl=rows.map(a=>a.wavelength_nm),xmin=Math.min(...wl),xmax=Math.max(...wl),ymin=0,ymax=1;
 axes(c,w,h,p,xmin,xmax,ymin,ymax,'波长 (nm)','面积加权反射率');let X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r),Y=y=>h-p.b-(y-ymin)/(ymax-ymin)*(h-p.t-p.b);
 function line(key,color,dash=[]){if(rows[0][key]==null)return;c.beginPath();c.strokeStyle=color;c.lineWidth=2.5;c.setLineDash(dash);rows.forEach((a,i)=>i?c.lineTo(X(a.wavelength_nm),Y(a[key])):c.moveTo(X(a.wavelength_nm),Y(a[key])));c.stroke();c.setLineDash([])}
 const curves=rows[0].reflectance_image_mirror!=null?[['reflectance_image_mirror','#626a73','裸镜反射像'],['reflectance_image_film_reflection','#157a8a','薄膜前表面'],['reflectance_image_film_transmit_reflect',colors.red,'透射再反射'],['reflectance_camera_spectrum',colors.blue,'相机光谱']]:[['reflectance_observed_pupil_weighted',colors.red,'观测'],['reflectance_film_unpolarized','#58a7b8','覆膜'],['reflectance_bare_mirror_unpolarized',colors.ink,'裸镜']];
 curves.forEach(([key,color])=>line(key,color));curves.forEach(([key,color,label],j)=>{let lx=p.l+j*210;c.fillStyle=color;c.fillRect(lx,14,18,3);c.fillStyle=colors.ink;c.fillText(label,lx+24,18);});
}
function drawEnergy(){let[c,w,h]=prep('energy'),rows=D.spectra[String(Number(slider.value))];if(!rows||!rows.length){c.fillStyle=colors.ink;c.font='18px sans-serif';c.fillText('当前轨迹点没有命中镜面，无法绘制能量分配。',60,80);return}let curves=[['reflectance_film_unpolarized',colors.red,'相干合成'],['reflectance_film_front_unpolarized','#157a8a','前表面反射'],['reflectance_film_transmit_reflect_unpolarized',colors.blue,'透射再反射'],['reflectance_film_interference_unpolarized','#7a4e8a','干涉项']];if(rows[0].reflectance_film_front_unpolarized==null)curves=[['reflectance_film_unpolarized',colors.red,'整体反射 R'],['absorptance_finite_film_layers_unpolarized',colors.teal,'薄膜吸收'],['transmittance_into_substrate_unpolarized',colors.blue,'进入基底']];let ymin=0;rows.forEach(a=>curves.forEach(([k])=>{if(a[k]<ymin)ymin=a[k]}));ymin=Math.min(0,ymin)-0.05;let p={l:68,r:22,t:42,b:45},wl=rows.map(a=>a.wavelength_nm),xmin=Math.min(...wl),xmax=Math.max(...wl),ymax=1;
  axes(c,w,h,p,xmin,xmax,ymin,ymax,'波长 (nm)','入射功率比例');let X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r),Y=y=>h-p.b-(y-ymin)/(ymax-ymin)*(h-p.t-p.b);
  curves.forEach(([key,color,label],j)=>{c.beginPath();c.strokeStyle=color;c.lineWidth=2.4;rows.forEach((a,i)=>i?c.lineTo(X(a.wavelength_nm),Y(a[key])):c.moveTo(X(a.wavelength_nm),Y(a[key])));c.stroke();let lx=p.l+j*200;c.fillStyle=color;c.fillRect(lx,16,18,3);c.fillStyle=colors.ink;c.fillText(label,lx+24,21)});
 }
 function update(){let i=Number(slider.value),r=rayNow();const pos=r.cube_center_xyz_mm||r.object_xyz_mm;document.getElementById('xvalue').textContent=`点 ${i+1}/${D.rays.length} · 立方体中心 (${fmt(pos[0])}, ${fmt(pos[1])}, ${fmt(pos[2])}) mm`;let proj=r.sensor_projection,frameText=proj?` · 像素 (${fmt(proj.pixel_x,0)}, ${fmt(proj.pixel_y,0)}) ${proj.in_frame?'在画幅内':'画幅外'}`:'';let patchFrame=r.object_patch_summary.sensor_projection_enabled?`${fmt(100*r.object_patch_summary.sensor_in_frame_fraction,0)}%`:'未计算';document.getElementById('status').textContent=`朝镜面 ${fmt(100*r.object_patch_summary.region_fractions.film,0)}% 落在高分子膜、${fmt(100*r.object_patch_summary.region_fractions.bare_mirror,0)}% 落在裸镜 · 交点 (${fmt(r.mirror_hit_xyz_mm[0])}, ${fmt(r.mirror_hit_xyz_mm[2])}) mm · θ=${fmt(r.incidence_deg)}° · 波长 ${fmt(D.setup.wavelength_start_nm,0)}–${fmt(D.setup.wavelength_end_nm,0)} nm · 画幅 ${patchFrame}${frameText}`;
let rgb=D.rgb[String(i)],rgbline=document.getElementById('rgb');rgbline.textContent=rgb?`实际命中 ${r.region==='film'?'覆膜区':'裸镜区'} · 观测线性 RGB R ${fmt(rgb.observed.R,3)} · G ${fmt(rgb.observed.G,3)} · B ${fmt(rgb.observed.B,3)}  |  覆膜 ${fmt(rgb.film.R,3)}/${fmt(rgb.film.G,3)}/${fmt(rgb.film.B,3)} · 裸镜 ${fmt(rgb.bare_mirror.R,3)}/${fmt(rgb.bare_mirror.G,3)}/${fmt(rgb.bare_mirror.B,3)}`:'RGB：未计算（配置文件尚无光源、物体反射率和相机响应曲线）';
document.getElementById('setup').textContent=`相机 (${fmt(D.setup.camera_x_mm,0)}, ${fmt(D.setup.camera_y_mm,0)}, ${fmt(D.setup.camera_height_mm,0)}) mm · 立方体 ${fmt(D.setup.object_width_mm,0)}×${fmt(D.setup.object_depth_mm||0,0)}×${fmt(D.setup.object_height_extent_mm,0)} mm`;drawSide(r);drawFront(r);drawSensor();drawSpectrum(r);drawEnergy()}
slider.addEventListener('input',update);update();
</script></body></html>'''
    output_path.write_text(template.replace("__MODEL_DATA__", payload), encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    config_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else base_dir / "optical_model_input.json"
    setup = load_setup(config_path)
    output_dir = base_dir / "optical_model_output"
    output_dir.mkdir(exist_ok=True)

    # Sample the cube-center trajectory, then trace specular rays from the face
    # that looks at the mirror. A coated hit is one geometric ray whose reflected
    # field is the sum of the polymer front surface and the light that went
    # through the stack and came back.
    path_positions = sample_motion_path(setup)
    face_positions = [mirror_facing_center(setup, point) for point in path_positions]
    rays = [mirror_intersection(setup, object_position_mm=point) for point in face_positions]
    for ray, center in zip(rays, path_positions):
        ray["cube_center_xyz_mm"] = [float(value) for value in np.asarray(center, dtype=float)]
    aperture_bundles = [trace_aperture_bundle(setup, point) for point in face_positions]
    object_patches = [trace_object_patch(setup, point) for point in face_positions]
    for index, ray in enumerate(rays):
        bundle = aperture_bundles[index]
        exact_patch_fractions = object_patch_region_fractions(
            setup, ray["object_xyz_mm"], [sample["camera_xyz_mm"] for sample in bundle]
        )
        ray["object_patch_summary"] = summarize_object_patch(object_patches[index], exact_patch_fractions)
        ray["object_patch_samples"] = object_patches[index]
        hit_counts = {region: sum(sample["region"] == region for sample in bundle)
                      for region in ("film", "bare_mirror", "miss")}
        ray["aperture_ray_count"] = len(bundle)
        ray["aperture_region_fractions"] = {key: count / len(bundle) for key, count in hit_counts.items()}
        ray["aperture_visible_fraction"] = (hit_counts["film"] + hit_counts["bare_mirror"]) / len(bundle)
        ray["aperture_bundle"] = bundle
        ray["path_sample_index"] = index
        ray["path_fraction"] = index / (len(rays) - 1)

    # One spectrum per mirror zone, at the mean incidence of the face rays in
    # that zone, then weight by the face area the camera actually sees.
    wavelengths = spectral_wavelength_grid(setup)
    spectra: dict[int, list[dict]] = {}
    for index, ray in enumerate(rays):
        fractions = ray["object_patch_summary"]["region_fractions"]
        samples = ray["object_patch_samples"]
        theta_film = mean_region_incidence(samples, "film")
        theta_bare = mean_region_incidence(samples, "bare_mirror")
        if fractions.get("film", 0.0) > 0.0 and theta_film is None:
            theta_film = ray["incidence_deg"]
        if fractions.get("bare_mirror", 0.0) > 0.0 and theta_bare is None:
            theta_bare = ray["incidence_deg"]
        film_rows = (tmm_spectrum(setup, wavelengths, theta_film)
                     if theta_film is not None and fractions.get("film", 0.0) > 0.0 else [])
        bare_rows = (tmm_spectrum(setup, wavelengths, theta_bare)
                     if theta_bare is not None and fractions.get("bare_mirror", 0.0) > 0.0 else [])
        spectra[index] = compose_camera_images(film_rows, bare_rows, fractions)
        ray["film_incidence_deg"] = theta_film
        ray["bare_incidence_deg"] = theta_bare

    rgb_values: dict[int, dict | None] = {}
    for index, ray in enumerate(rays):
        rows = spectra[index]
        rgb_values[index] = (
            rgb_response(rows, setup.rgb_inputs, ray["region"], ray["aperture_region_fractions"])
            if rows and setup.rgb_inputs else None
        )

    csv_path = output_dir / "film_spectrum.csv"
    sample_rows = next((rows for rows in spectra.values() if rows), [])
    fieldnames = ["path_sample_index", "path_fraction", "object_x_mm", "object_y_mm", "object_z_mm", "incidence_deg", "mirror_region", "aperture_ray_count", "aperture_visible_fraction", "aperture_film_fraction", "aperture_bare_mirror_fraction", "object_surface_sample_count", "object_surface_film_fraction", "object_surface_bare_mirror_fraction", "object_surface_miss_fraction", "object_surface_sensor_in_frame_fraction", "sensor_x_mm", "sensor_y_mm", "pixel_x", "pixel_y", "sensor_in_frame"]
    if sample_rows:
        fieldnames += list(sample_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, ray in enumerate(rays):
            base_row = {
                "path_sample_index": index,
                "path_fraction": ray["path_fraction"],
                "object_x_mm": ray["object_xyz_mm"][0],
                "object_y_mm": ray["object_xyz_mm"][1],
                "object_z_mm": ray["object_xyz_mm"][2],
                "incidence_deg": ray["incidence_deg"],
                "mirror_region": ray["region"],
                "aperture_ray_count": ray["aperture_ray_count"],
                "aperture_visible_fraction": ray["aperture_visible_fraction"],
                "aperture_film_fraction": ray["aperture_region_fractions"]["film"],
                "aperture_bare_mirror_fraction": ray["aperture_region_fractions"]["bare_mirror"],
                "object_surface_sample_count": ray["object_patch_summary"]["sample_count"],
                "object_surface_film_fraction": ray["object_patch_summary"]["region_fractions"]["film"],
                "object_surface_bare_mirror_fraction": ray["object_patch_summary"]["region_fractions"]["bare_mirror"],
                "object_surface_miss_fraction": ray["object_patch_summary"]["region_fractions"]["miss"],
                "object_surface_sensor_in_frame_fraction": (
                    ray["object_patch_summary"]["sensor_in_frame_fraction"]
                    if ray["object_patch_summary"]["sensor_projection_enabled"] else ""
                ),
                "sensor_x_mm": (ray["sensor_projection"] or {}).get("sensor_x_mm", ""),
                "sensor_y_mm": (ray["sensor_projection"] or {}).get("sensor_y_mm", ""),
                "pixel_x": (ray["sensor_projection"] or {}).get("pixel_x", ""),
                "pixel_y": (ray["sensor_projection"] or {}).get("pixel_y", ""),
                "sensor_in_frame": (ray["sensor_projection"] or {}).get("in_frame", ""),
            }
            if not spectra[index]:
                writer.writerow(base_row)
                continue
            for row in spectra[index]:
                writer.writerow({**base_row, **row})

    visible_rays = [ray for ray in rays if ray["within_mirror"]]
    if visible_rays:
        reference_xyz = np.array([setup.object_x_mm, setup.object_y_mm, setup.object_height_mm], dtype=float)
        reference_ray = min(visible_rays, key=lambda sample: np.linalg.norm(
            np.asarray(sample.get("cube_center_xyz_mm", sample["object_xyz_mm"])) - reference_xyz))
        display_spectra = {reference_ray["path_sample_index"]: spectra[reference_ray["path_sample_index"]]}
    else:
        display_spectra = {}
    plot_geometry(setup, rays, output_dir / "system_geometry.png")
    plot_spectrum(display_spectra, rays, output_dir / "thin_film_spectrum.png")
    plot_energy_budget(setup, rays, spectra, output_dir / "thin_film_energy_budget.png")
    write_interactive_viewer(setup, rays, spectra, rgb_values, output_dir / "optical_viewer.html")
    central_face = mirror_facing_center(
        setup, [setup.object_x_mm, setup.object_y_mm, setup.object_height_mm]
    )
    central_ray = mirror_intersection(setup, object_position_mm=central_face)
    central_ray["cube_center_xyz_mm"] = [setup.object_x_mm, setup.object_y_mm, setup.object_height_mm]
    all_spectral_rows = [row for rows in spectra.values() for row in rows]
    geometry_alignment_error = max(
        (abs(1.0 - ray["reflection_law_alignment"]) for ray in rays), default=0.0
    )
    aperture_alignment_error = max(
        (abs(1.0 - sample["reflection_law_alignment"])
         for bundle in aperture_bundles for sample in bundle), default=0.0
    )
    aperture_fraction_error = max(
        (abs(sum(ray["aperture_region_fractions"].values()) - 1.0) for ray in rays), default=0.0
    )
    spectral_checks_evaluated = bool(all_spectral_rows)
    max_energy_balance_error = (
        max(max(row["energy_balance_error_s"], row["energy_balance_error_p"])
            for row in all_spectral_rows)
        if spectral_checks_evaluated else None
    )
    optics_checks = {
        "ray_reflection_law_max_alignment_error": geometry_alignment_error,
        "ray_reflection_law_pass": geometry_alignment_error < 1e-10,
        "aperture_ray_reflection_law_max_alignment_error": aperture_alignment_error,
        "aperture_ray_reflection_law_pass": aperture_alignment_error < 1e-10,
        "aperture_region_fraction_max_sum_error": aperture_fraction_error,
        "aperture_region_fraction_pass": aperture_fraction_error < 1e-12,
        "spectral_sample_count": len(all_spectral_rows),
        "spectral_checks_evaluated": spectral_checks_evaluated,
        "reflectance_transmittance_bounds_pass": (
            all(
                -1e-7 <= row["reflectance_film_unpolarized"] <= 1.0 + 1e-7
                and -1e-7 <= row["transmittance_into_substrate_unpolarized"] <= 1.0 + 1e-7
                and -1e-7 <= row["absorptance_finite_film_layers_unpolarized"] <= 1.0 + 1e-7
                for row in all_spectral_rows
            ) if spectral_checks_evaluated else None
        ),
        "energy_balance_pass": (
            max_energy_balance_error < 1e-7 if spectral_checks_evaluated else None
        ),
        "max_energy_balance_error_s_or_p": max_energy_balance_error,
        "max_finite_film_absorptance": (
            max(row["absorptance_finite_film_layers_unpolarized"] for row in all_spectral_rows)
            if spectral_checks_evaluated else None
        ),
    }
    report = {
        "model_status": "illustrative defaults; replace geometry and optical constants with measured values",
        "config_file": str(config_path),
        "setup": asdict(setup),
        "central_ray": central_ray,
        "motion_ray_samples": rays,
        "spectral_scan": {
            "start_nm": float(wavelengths[0]),
            "end_nm": float(wavelengths[-1]),
            "nominal_step_nm": setup.wavelength_step_nm,
            "sample_count_per_ray": int(len(wavelengths)),
        },
        "dispersion_coverage": dispersion_coverage_summary(setup),
        "optics_checks": optics_checks,
        "camera_aperture_model": {
            "diameter_mm": setup.camera_aperture_diameter_mm,
            "samples_per_object_position": len(aperture_camera_points(setup)),
            "sampling": "deterministic equal-area Vogel disk; equal weights",
            "mean_visible_fraction": float(np.mean([ray["aperture_visible_fraction"] for ray in rays])),
            "mean_film_fraction": float(np.mean([ray["aperture_region_fractions"]["film"] for ray in rays])),
            "mean_bare_mirror_fraction": float(np.mean([ray["aperture_region_fractions"]["bare_mirror"] for ray in rays])),
        },
        "camera_imaging_model": camera_imaging_summary(setup, rays),
        "object_surface_model": {
            "width_mm": setup.object_width_mm,
            "depth_mm": setup.object_depth_mm,
            "height_extent_mm": setup.object_height_extent_mm,
            "grid_samples_x": setup.object_surface_samples_x if setup.object_width_mm > 0 else 1,
            "grid_samples_z": setup.object_surface_samples_z if setup.object_height_extent_mm > 0 else 1,
            "sampling": "stratified equal-area cell centers; equal weights",
            "coverage_method": "analytic mirror-plane rectangle clipping; equal-weight pupil average",
            "mean_region_fractions": {
                key: float(np.mean([ray["object_patch_summary"]["region_fractions"][key] for ray in rays]))
                for key in ("film", "bare_mirror", "miss")
            },
            "mean_sensor_in_frame_fraction": (
                float(np.mean([ray["object_patch_summary"]["sensor_in_frame_fraction"] for ray in rays]))
                if setup.camera_focal_length_mm is not None else None
            ),
        },
        "camera_rgb_relative": rgb_values,
        "camera_rgb_status": "computed from configured SPD, object reflectance and RGB sensitivity curves" if setup.rgb_inputs else "not computed: measured illuminant, object reflectance, and camera RGB sensitivity curves are required",
        "spectral_angle_samples_deg": [ray["incidence_deg"] for ray in rays if ray["within_mirror"]],
        "outputs": ["film_spectrum.csv", "system_geometry.png", "thin_film_spectrum.png", "optical_viewer.html"],
        "polarization": "unpolarized average of s and p",
        "tmm_stack": f"ambient | {len(setup.film_layers)} coherent film layer(s) | semi-infinite absorbing mirror substrate",
        "limitations": [
            "Polymer n,k are the Zhang et al. 2020 tabulated values redistributed by refractiveindex.info under CC0. Layer thicknesses are a quarter-wave design at 560 nm for this camera angle, not a measured coating.",
            "The metal substrate optical constants are still placeholders.",
            "On a coated hit the front-surface wave and the transmit-then-reflect wave leave along the same ray. The camera spectrum is their coherent sum, plus the separate bare-mirror image.",
            "Power that enters the metal is absorbed there and does not return to the camera.",
            "Camera RGB is computed only when measured or supplied illuminant, object reflectance and RGB sensitivity curves are configured.",
            "Face rays are equal-weight. Lens vignetting, BRDF, and motion blur are not modeled.",
        ],
    }
    (output_dir / "model_setup.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Outputs: {output_dir}")
    print("Central ray:")
    print(json.dumps(central_ray, indent=2, ensure_ascii=False))
    print(f"Visible motion samples: {sum(ray['within_mirror'] for ray in rays)}/{len(rays)}")


if __name__ == "__main__":
    main()
