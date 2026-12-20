"""Render the picture recorded by the on-axis camera.

The red cube sits in front of the mirror and to the left of its centerline.
Its reflection crosses the film boundary, so the camera can record every
return this mirror produces. There are at most three:

- bare metal, where the mirror is uncoated
- the film's own reflection
- light that transmits through the film, reflects from the metal, and
  transmits back out

The last path is filtered by the measured transmittance, so its spectrum
changes. The two film paths leave along the same ray and add on the sensor.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from optical_model import load_setup, mirror_intersection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "optical_model_output" / "camera_view.png"
# Drawn with secrets.choice from the 26 samples in
# https://github.com/8cheh/Specdata_bache (reflection/B3/B3.txt).
FILM_SAMPLE = "B3"
FILM_SPECTRUM = ROOT / "data" / "specdata_bache" / "reflection" / FILM_SAMPLE / f"{FILM_SAMPLE}.txt"
FILM_TRANSMISSION = ROOT / "data" / "specdata_bache" / "transmission" / FILM_SAMPLE / f"{FILM_SAMPLE}.txt"

# Left-front of the mirror. The height puts the reflected cube across the
# film boundary, so the bare-metal image and the film image are both in frame.
CUBE_CENTER = np.array([-110.0, 180.0, 125.0], dtype=np.float64)
CUBE_SIZE = 20.0
FILM_Z = 200.0


def basis(camera: np.ndarray, look: np.ndarray):
    forward = look - camera
    forward = forward / np.linalg.norm(forward)
    right = np.array([1.0, 0.0, 0.0])
    right = right - np.dot(right, forward) * forward
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)
    up = up / np.linalg.norm(up)
    return forward, right, up


def project(points: np.ndarray, camera, forward, right, up):
    delta = points - camera
    depth = delta @ forward
    return (delta @ right) / depth, (delta @ up) / depth, depth


def frame_scene(camera, points):
    look = np.array([0.0, 0.0, 160.0])
    forward = right = up = None
    xs = ys = None
    for _ in range(8):
        forward, right, up = basis(camera, look)
        xs, ys, depth = project(points, camera, forward, right, up)
        if np.any(depth <= 1.0):
            break
        center_x = 0.5 * (xs.min() + xs.max())
        center_y = 0.5 * (ys.min() + ys.max())
        distance = np.linalg.norm(look - camera)
        shifted = camera + (forward + right * center_x + up * center_y) * distance
        look = np.array([shifted[0], 0.0, float(np.clip(shifted[2], 20.0, 380.0))])
    half_x = float(max(-xs.min(), xs.max()) * 1.10)
    half_y = float(max(-ys.min(), ys.max()) * 1.10)
    return look, forward, right, up, half_x, half_y


def load_percent_spectrum(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line[0].isalpha():
            continue
        wavelength_nm, signal_percent = line.split()
        rows.append((float(wavelength_nm), float(signal_percent)))
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def spectrum_colors(reflection_path: Path, transmission_path: Path):
    """Camera color of the three returns from the measured B3 spectra.

    Visible color uses 400-680 nm. The dataset flags 700-860 nm as a likely
    diffraction artefact, so that band is left out. Reflectance and
    transmittance are the spectrometer curves of the film in air. On the
    metal mirror the camera adds the film reflection to the light that
    passes through, reflects, and passes back. The return is multiplied by
    T(lambda) twice, which changes its spectrum.
    """
    reflect_nm, reflect_percent = load_percent_spectrum(reflection_path)
    transmit_nm, transmit_percent = load_percent_spectrum(transmission_path)
    wavelength = np.arange(400.0, 681.0, 2.0)
    front = np.clip(np.interp(wavelength, reflect_nm, reflect_percent) / 100.0, 0.0, 1.0)
    transmitted = np.clip(np.interp(wavelength, transmit_nm, transmit_percent) / 100.0, 0.0, 1.0)
    bare = np.full_like(front, 0.965)
    bounce = np.clip(front * bare, 0.0, 0.99)
    returned = np.clip(transmitted ** 2 * bare / (1.0 - bounce), 0.0, 1.0)
    coated = np.clip(front + returned, 0.0, 1.0)
    sensor = np.stack([
        np.exp(-0.5 * ((wavelength - 605.0) / 48.0) ** 2),
        np.exp(-0.5 * ((wavelength - 545.0) / 38.0) ** 2),
        np.exp(-0.5 * ((wavelength - 445.0) / 32.0) ** 2),
    ], axis=1)

    def to_rgb(spec: np.ndarray) -> np.ndarray:
        num = np.trapezoid(spec[:, None] * sensor, wavelength, axis=0)
        den = np.trapezoid(sensor, wavelength, axis=0)
        return (num / den).astype(np.float32)

    red_sensor = sensor[:, 0]
    def band(spec: np.ndarray) -> float:
        return float(np.trapezoid(spec * red_sensor, wavelength) / np.trapezoid(red_sensor, wavelength))

    # The cube is red. Mirror spectra weight that red before it reaches the sensor.
    paint_rgb = np.array([0.82, 0.045, 0.040], dtype=np.float32)
    paint = 0.02 + 0.90 / (1.0 + np.exp(-(wavelength - 620.0) / 10.0))
    paint_seen = np.maximum(to_rgb(paint), 1e-6)

    def through_mirror(mirror: np.ndarray) -> np.ndarray:
        return paint_rgb * (to_rgb(paint * mirror) / paint_seen)

    return {
        "cube": paint_rgb,
        "cube_film": through_mirror(coated),
        "cube_bare": through_mirror(bare),
        "cube_front": through_mirror(front),
        "cube_return": through_mirror(returned),
        "film": to_rgb(coated),
        "bare": to_rgb(bare),
        "front_rgb": to_rgb(front),
        "return_rgb": to_rgb(returned),
        "red_front": band(front),
        "red_return": band(returned),
        "red_film": band(coated),
        "red_bare": band(bare),
        "t_at_450": float(np.interp(450.0, wavelength, transmitted)),
        "t_at_550": float(np.interp(550.0, wavelength, transmitted)),
        "t_at_650": float(np.interp(650.0, wavelength, transmitted)),
        "front_at_550": float(np.interp(550.0, wavelength, front)),
        "return_at_550": float(np.interp(550.0, wavelength, returned)),
    }


def srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, None)
    encoded = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(encoded, 0.0, 1.0)


def intersect_aabb(origin, direction, box_min, box_max, t_start=0.05):
    direction = np.where(np.abs(direction) < 1e-8, np.copysign(1e-8, direction), direction)
    inv = 1.0 / direction
    t0 = (box_min - origin) * inv
    t1 = (box_max - origin) * inv
    t_near = np.minimum(t0, t1)
    t_far = np.maximum(t0, t1)
    t_enter = np.max(t_near, axis=-1)
    t_exit = np.min(t_far, axis=-1)
    hit = (t_exit >= t_enter) & (t_exit > t_start)
    distance = np.where(t_enter > t_start, t_enter, t_exit)
    axis = np.argmax(t_near, axis=-1)
    normal = np.zeros_like(direction, dtype=np.float32)
    for channel in range(3):
        chosen = axis == channel
        normal[..., channel] = np.where(chosen, -np.sign(direction[..., channel]), 0.0)
    return hit, distance.astype(np.float32), normal


def shade(normal, albedo, light, fill):
    key = np.clip(np.sum(normal * light, axis=-1), 0.0, None)
    soft = np.clip(np.sum(normal * fill, axis=-1), 0.0, None)
    lighting = np.clip(0.44 + 0.58 * key + 0.18 * soft, 0.0, 1.05)
    return albedo * lighting[..., None]


def render():
    setup = load_setup(Path(__file__).resolve().parent / "optical_model_input.json")
    camera = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm], dtype=np.float64)
    half = CUBE_SIZE / 2.0
    cube_min = CUBE_CENTER - half
    cube_max = CUBE_CENTER + half
    corners = np.array([
        [x, y, z]
        for x in (cube_min[0], cube_max[0])
        for y in (cube_min[1], cube_max[1])
        for z in (cube_min[2], cube_max[2])
    ])
    hits = []
    for corner in corners:
        info = mirror_intersection(setup, object_position_mm=corner)
        hits.append(info)
        if not info["within_mirror"]:
            raise RuntimeError(f"Cube corner {corner.tolist()} does not reflect onto the mirror")
    center_hit = mirror_intersection(setup, object_position_mm=CUBE_CENTER)
    colors = spectrum_colors(FILM_SPECTRUM, FILM_TRANSMISSION)

    mirror_half_x = setup.mirror_width_mm / 2.0
    frame = 16.0
    scene_points = [corners]
    scene_points.append(np.array([
        [-mirror_half_x - frame, 0.0, 0.0],
        [mirror_half_x + frame, 0.0, 0.0],
        [-mirror_half_x - frame, 0.0, setup.mirror_height_mm + frame],
        [mirror_half_x + frame, 0.0, setup.mirror_height_mm + frame],
        [-mirror_half_x - 48.0, 0.0, 200.0],
        [mirror_half_x + 48.0, 0.0, 200.0],
        [CUBE_CENTER[0] - 50.0, CUBE_CENTER[1] + 70.0, 0.0],
        [CUBE_CENTER[0] + 50.0, CUBE_CENTER[1] + 70.0, 0.0],
    ]))
    points = np.vstack(scene_points)
    look, forward, right, up, half_x, half_y = frame_scene(camera, points)

    long_side = 1500
    if half_x >= half_y:
        width = long_side
        height = max(16, int(round(long_side * half_y / half_x)))
    else:
        height = long_side
        width = max(16, int(round(long_side * half_x / half_y)))
    scale = 2
    render_h = height * scale
    render_w = width * scale
    jj, ii = np.indices((render_h, render_w))
    nx = ((ii + 0.5) / render_w * 2.0 - 1.0) * half_x
    ny = (1.0 - (jj + 0.5) / render_h * 2.0) * half_y
    direction = forward + right * nx[..., None] + up * ny[..., None]
    direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    direction = direction.astype(np.float32)
    camera32 = camera.astype(np.float32)

    light = np.array([0.22, -0.48, 0.85], dtype=np.float32)
    light /= np.linalg.norm(light)
    fill = np.array([-0.35, 0.55, 0.45], dtype=np.float32)
    fill /= np.linalg.norm(fill)
    cube_min32 = cube_min.astype(np.float32)
    cube_max32 = cube_max.astype(np.float32)
    cube_rgb = colors["cube"]
    wall_rgb = np.array([0.73, 0.71, 0.67], dtype=np.float32)
    frame_rgb = np.array([0.16, 0.16, 0.17], dtype=np.float32)
    floor_rgb = np.array([0.58, 0.46, 0.32], dtype=np.float32)

    image = np.zeros((render_h, render_w, 3), dtype=np.float32)
    cube_hit, cube_t, cube_n = intersect_aabb(camera32, direction, cube_min32, cube_max32, t_start=0.2)

    dy = direction[..., 1]
    mirror_t = np.where(dy < -1e-6, -camera32[1] / dy, np.float32(np.inf)).astype(np.float32)
    mirror_point = camera32 + direction * mirror_t[..., None]
    on_glass = (
        np.isfinite(mirror_t)
        & (np.abs(mirror_point[..., 0]) <= mirror_half_x)
        & (mirror_point[..., 2] >= 0.0)
        & (mirror_point[..., 2] <= setup.mirror_height_mm)
    )
    on_frame = (
        np.isfinite(mirror_t)
        & (np.abs(mirror_point[..., 0]) <= mirror_half_x + frame)
        & (mirror_point[..., 2] >= 0.0)
        & (mirror_point[..., 2] <= setup.mirror_height_mm + frame)
        & ~on_glass
    )
    on_wall = (
        np.isfinite(mirror_t)
        & (np.abs(mirror_point[..., 0]) <= mirror_half_x + 220.0)
        & (mirror_point[..., 2] >= 0.0)
        & (mirror_point[..., 2] <= setup.mirror_height_mm + 180.0)
        & ~on_glass
        & ~on_frame
    )

    dz = direction[..., 2]
    floor_t = np.where(dz < -1e-6, -camera32[2] / dz, np.float32(np.inf)).astype(np.float32)
    floor_point = camera32 + direction * floor_t[..., None]
    on_floor = np.isfinite(floor_t) & (floor_point[..., 1] > 0.0) & (np.abs(floor_point[..., 0]) < 900.0)

    nearest = np.full((render_h, render_w), np.float32(np.inf))
    nearest = np.where(cube_hit, np.minimum(nearest, cube_t), nearest)
    nearest = np.where(on_glass, np.minimum(nearest, mirror_t), nearest)
    nearest = np.where(on_frame, np.minimum(nearest, mirror_t), nearest)
    nearest = np.where(on_wall, np.minimum(nearest, mirror_t), nearest)
    nearest = np.where(on_floor, np.minimum(nearest, floor_t), nearest)

    see_cube = cube_hit & (cube_t <= nearest + 1e-3)
    image[see_cube] = shade(cube_n[see_cube], cube_rgb, light, fill)

    wall_n = np.zeros_like(direction)
    wall_n[..., 1] = 1.0
    see_frame = on_frame & (np.abs(mirror_t - nearest) < 1e-2) & ~see_cube
    see_wall = on_wall & (np.abs(mirror_t - nearest) < 1e-2) & ~see_cube
    image[see_frame] = shade(wall_n[see_frame], frame_rgb, light, fill)
    image[see_wall] = shade(wall_n[see_wall], wall_rgb, light, fill)

    see_floor = on_floor & (np.abs(floor_t - nearest) < 1e-2) & ~see_cube
    floor_n = np.zeros_like(direction)
    floor_n[..., 2] = 1.0
    image[see_floor] = shade(floor_n, floor_rgb, light, fill)[see_floor]

    see_mirror = on_glass & (np.abs(mirror_t - nearest) < 1e-2) & ~see_cube
    reflected = direction * np.array([1.0, -1.0, 1.0], dtype=np.float32)
    reflected = reflected / np.linalg.norm(reflected, axis=-1, keepdims=True)
    reflect_origin = mirror_point + reflected * np.float32(0.6)
    reflected_cube, reflected_t, reflected_n = intersect_aabb(
        reflect_origin, reflected, cube_min32, cube_max32, t_start=0.2,
    )
    reflect_dz = reflected[..., 2]
    reflect_floor_t = np.where(reflect_dz < -1e-6, -reflect_origin[..., 2] / reflect_dz, np.float32(np.inf))
    reflect_floor_point = reflect_origin + reflected * reflect_floor_t[..., None]
    reflect_floor = np.isfinite(reflect_floor_t) & (reflect_floor_point[..., 1] > 0.0)
    cube_in_mirror = reflected_cube & see_mirror & (reflected_t < reflect_floor_t)
    floor_in_mirror = reflect_floor & see_mirror & ~cube_in_mirror

    film_side = mirror_point[..., 2] <= FILM_Z
    cube_tint = np.where(film_side[..., None], colors["cube_film"], colors["cube_bare"])
    room_tint = np.where(film_side[..., None], colors["film"], colors["bare"])
    reflected_cube_color = shade(reflected_n, cube_tint, light, fill)
    reflected_floor_n = np.zeros_like(reflected)
    reflected_floor_n[..., 2] = 1.0
    reflected_floor_color = shade(reflected_floor_n, floor_rgb, light, fill) * room_tint
    image[cube_in_mirror] = reflected_cube_color[cube_in_mirror]
    image[floor_in_mirror] = reflected_floor_color[floor_in_mirror]

    uncovered = nearest == np.float32(np.inf)
    image[uncovered] = np.array([0.45, 0.48, 0.52], dtype=np.float32)

    finished = image.reshape(height, scale, width, scale, 3).mean(axis=(1, 3))
    encoded = (srgb(finished) * 255.0 + 0.5).astype(np.uint8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT, encoded)

    print(f"image {OUT}")
    print(f"size {width}x{height}")
    print(f"camera {camera.tolist()} look {[round(v, 1) for v in look.tolist()]}")
    print(f"cube_center {CUBE_CENTER.tolist()} size {CUBE_SIZE}")
    print(
        "reflection_center "
        f"{[round(v, 1) for v in center_hit['mirror_hit_xyz_mm']]} "
        f"region {center_hit['region']} incidence {center_hit['incidence_deg']:.2f}"
    )
    print(
        f"film_sample {FILM_SAMPLE} "
        f"R550 {colors['front_at_550']:.3f} T450 {colors['t_at_450']:.3f} "
        f"T550 {colors['t_at_550']:.3f} T650 {colors['t_at_650']:.3f} "
        f"return550 {colors['return_at_550']:.3f}"
    )
    print(
        "red_band "
        f"bare {colors['red_bare']:.3f} front {colors['red_front']:.3f} "
        f"return {colors['red_return']:.3f} film_sum {colors['red_film']:.3f}"
    )
    print(
        "cube_rgb "
        f"bare {colors['cube_bare'].round(3).tolist()} "
        f"front {colors['cube_front'].round(3).tolist()} "
        f"return {colors['cube_return'].round(3).tolist()} "
        f"film_sum {colors['cube_film'].round(3).tolist()}"
    )
    print(
        "mirror_rgb "
        f"bare {colors['bare'].round(3).tolist()} "
        f"front {colors['front_rgb'].round(3).tolist()} "
        f"return {colors['return_rgb'].round(3).tolist()} "
        f"film_sum {colors['film'].round(3).tolist()}"
    )
    print(f"pixels cube {int(see_cube[::scale, ::scale].sum())} reflection {int(cube_in_mirror[::scale, ::scale].sum())}")
    regions = [hit["region"] for hit in hits]
    print(f"corner_regions {regions}")


if __name__ == "__main__":
    render()
