"""Specular tracer for a bare mirror and a tilted polymer slab.

User frame, millimetres: table z=0, mirror y=0, width along x, height along z.
Camera and object are in y>0.

A camera ray is split at each film face into a reflection and a transmission.
The returns are kept apart:

- direct: the ray reaches the cube with no reflection
- bare: reflection on the mirror, film never crossed
- film: reflection on the film, mirror never reached
- through: the ray crosses the film and reflects on the mirror
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
import warnings

import numpy as np

from specsee.kernel import pack_film_geom, trace_wavelength
from specsee.materials import (
    XYZ_TO_SRGB,
    aluminum_nk,
    aluminum_r,
    b3_bulk_transmission,
    b3_range_status,
    b3_transmission_report,
    cie_xyz_bar,
    cube_paint,
    d65,
    pmma_n,
    polymer_k,
)

EPS = 1e-4
GEOM_EPS = 1e-9
KIND_NAME = {
    0: "direct",
    1: "bare",
    2: "film",
    3: "through",
    4: "table",
    5: "sky",
    6: "other",
}


@dataclass
class Scene:
    camera_x: float = 0.0
    camera_y: float = 600.0
    camera_z: float = 450.0
    camera_mode: str = "fixed"  # fixed | follow_mirror
    look_at_x: float = 0.0
    look_at_y: float = -180.0
    look_at_z: float = 125.0
    cube_x: float = 0.0
    cube_y: float = 180.0
    cube_z: float = 125.0
    cube_size: float = 20.0
    mirror_width: float = 300.0
    mirror_height: float = 400.0
    film_x: float = -55.0
    film_y: float = 45.0
    film_z: float = 210.0
    film_yaw_deg: float = 0.0
    film_pitch_deg: float = 0.0
    film_width: float = 70.0
    film_height: float = 70.0
    film_thickness: float = 1.0
    film_n: float = 1.50
    film_preset: str = "polymer"  # polymer | b3 | clear
    light_x: float = 70.0
    light_y: float = 250.0
    light_z: float = 520.0
    wavelength_start: float = 440.0
    wavelength_stop: float = 680.0
    wavelength_count: int = 16
    image_width: int = 560
    image_height: int = 392
    fov_deg: float = 40.0
    max_depth: int = 10
    exposure: float = 1.0

    def camera(self) -> np.ndarray:
        return np.array([self.camera_x, self.camera_y, self.camera_z], dtype=float)

    def fixed_look_at(self) -> np.ndarray:
        return np.array([self.look_at_x, self.look_at_y, self.look_at_z], dtype=float)

    def camera_look_at(self) -> np.ndarray:
        if self.camera_mode == "follow_mirror":
            return np.array([self.cube_x, -self.cube_y, self.cube_z], dtype=float)
        return self.fixed_look_at()

    def cube(self) -> np.ndarray:
        return np.array([self.cube_x, self.cube_y, self.cube_z], dtype=float)

    def light(self) -> np.ndarray:
        return np.array([self.light_x, self.light_y, self.light_z], dtype=float)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-15)


def film_basis(scene: Scene):
    yaw = np.radians(scene.film_yaw_deg)
    pitch = np.radians(scene.film_pitch_deg)
    normal = np.array([
        np.sin(yaw) * np.cos(pitch),
        np.cos(yaw) * np.cos(pitch),
        np.sin(pitch),
    ])
    normal = normal / np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, normal)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    axis_u = np.cross(up, normal)
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    axis_v /= np.linalg.norm(axis_v)
    center = np.array([scene.film_x, scene.film_y, scene.film_z], dtype=float)
    half = 0.5 * scene.film_thickness
    front = center + normal * half
    back = center - normal * half
    return normal, axis_u, axis_v, front, back


def aim_film(scene: Scene) -> Scene:
    """Turn the film so its centre reflects the cube centre into the camera."""
    center = np.array([scene.film_x, scene.film_y, scene.film_z], dtype=float)
    normal = unit(unit(scene.cube() - center) + unit(scene.camera() - center))
    if normal[1] < 0:
        normal = -normal
    scene.film_yaw_deg = float(np.degrees(np.arctan2(normal[0], normal[1])))
    scene.film_pitch_deg = float(np.degrees(np.arctan2(normal[2], np.hypot(normal[0], normal[1]))))
    return scene


def _plane_hit(origin, direction, point, normal, axis_u, axis_v, half_u, half_v):
    denom = direction @ normal
    offset = point - origin
    numer = np.einsum("ij,ij->i", offset, np.broadcast_to(normal, offset.shape))
    safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
    t = numer / safe
    hit = origin + direction * t[:, None]
    local = hit - point
    inside = (
        (t > EPS)
        & (np.abs(denom) > 1e-8)
        & (np.abs(local @ axis_u) <= half_u)
        & (np.abs(local @ axis_v) <= half_v)
    )
    return np.where(inside, t, np.inf)


def _cube_hit(origin, direction, scene: Scene):
    center = scene.cube()
    half = 0.5 * scene.cube_size
    bounds_min = center - half
    bounds_max = center + half
    t_min = np.full(len(origin), -np.inf)
    t_max = np.full(len(origin), np.inf)
    for axis in range(3):
        d = direction[:, axis]
        o = origin[:, axis]
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1.0, d)
        t1 = (bounds_min[axis] - o) / safe
        t2 = (bounds_max[axis] - o) / safe
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)
        t_min = np.maximum(t_min, t_near)
        t_max = np.minimum(t_max, t_far)
        missed = parallel & ((o < bounds_min[axis]) | (o > bounds_max[axis]))
        t_min = np.where(missed, np.inf, t_min)
        t_max = np.where(missed, -np.inf, t_max)
    hit = (t_max >= t_min) & (t_min > EPS)
    return np.where(hit, t_min, np.inf)


def _reflect(direction, normal):
    normal = np.asarray(normal, dtype=float)
    if direction.ndim == 1:
        return direction - 2.0 * np.dot(direction, normal) * normal
    return direction - 2.0 * np.sum(direction * normal, axis=1, keepdims=True) * normal


def _refract(direction, normal, n1, n2):
    cos_i = -np.sum(direction * normal, axis=1)
    eta = n1 / n2
    sin2_t = eta * eta * np.maximum(0.0, 1.0 - cos_i * cos_i)
    tir = sin2_t > 1.0
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
    transmitted = eta[:, None] * direction + (eta * cos_i - cos_t)[:, None] * normal
    return unit(transmitted), tir, cos_i, cos_t


def camera_basis(scene: Scene, look_at=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal camera frame shared by the raster tracer and kinematics."""
    camera = scene.camera()
    target = scene.camera_look_at() if look_at is None else np.asarray(look_at, dtype=float)
    delta = target - camera
    dist = float(np.linalg.norm(delta))
    if dist <= GEOM_EPS:
        raise ValueError("相机位置与瞄准点重合，无法构造相机坐标系")
    forward = delta / dist
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, world_up))) > 0.999:
        world_up = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return camera, forward, right, up


def project_point(point, scene: Scene, basis) -> np.ndarray | None:
    """Project a 3D point into continuous pixel coordinates (u, v) in [0, W] x [0, H].

    Origin is the top-left corner of pixel (0, 0); raster pixel index (col, row)
    is sampled at its centre (col + 0.5, row + 0.5).
    """
    camera, forward, right, up = basis
    direction = np.asarray(point, dtype=float) - camera
    depth = float(np.dot(direction, forward))
    if depth <= GEOM_EPS:
        return None
    half_h = np.tan(np.radians(scene.fov_deg) * 0.5)
    half_w = half_h * scene.image_width / scene.image_height
    x = float(np.dot(direction, right) / depth)
    y = float(np.dot(direction, up) / depth)
    col = (x / half_w * 0.5 + 0.5) * scene.image_width
    row = (0.5 - y / half_h * 0.5) * scene.image_height
    return np.array([col, row], dtype=float)


def camera_rays(scene: Scene, look_at=None):
    """Primary camera rays sampled at pixel centres (col + 0.5, row + 0.5)."""
    camera, forward, right, up = camera_basis(scene, look_at=look_at)
    width, height = scene.image_width, scene.image_height
    aspect = width / height
    half_h = np.tan(np.radians(scene.fov_deg) * 0.5)
    half_w = half_h * aspect
    xs = (np.arange(width) + 0.5) / width * 2 - 1
    ys = 1 - (np.arange(height) + 0.5) / height * 2
    grid_x, grid_y = np.meshgrid(xs, ys)
    direction = (
        forward
        + grid_x.reshape(-1, 1) * half_w * right
        + grid_y.reshape(-1, 1) * half_h * up
    )
    direction = unit(direction)
    origin = np.repeat(camera[None, :], len(direction), axis=0)
    return origin, direction, camera, forward, right, up


def bulk_alpha_per_mm(scene: Scene, wavelength_nm: float, n_film: float) -> float:
    if scene.film_preset == "clear":
        return 0.0
    if scene.film_preset == "b3":
        bulk = b3_bulk_transmission(wavelength_nm, n_film)
        return float(-np.log(bulk) / max(scene.film_thickness, 1e-3))
    k = float(polymer_k(np.array([wavelength_nm]))[0])
    # k is defined with wavelength in µm and length in µm; convert to 1/mm.
    alpha_per_um = 4.0 * np.pi * k / (wavelength_nm / 1000.0)
    return float(alpha_per_um * 1000.0)


def spectral_transmission(scene: Scene, wavelength_nm: float, lengths_mm: np.ndarray, crossings: np.ndarray) -> np.ndarray:
    if scene.film_preset == "clear":
        return np.ones_like(lengths_mm)
    if scene.film_preset == "b3":
        bulk = b3_bulk_transmission(wavelength_nm, float(pmma_n(wavelength_nm)))
        return bulk ** crossings
    alpha = bulk_alpha_per_mm(scene, wavelength_nm, float(pmma_n(wavelength_nm)))
    return np.exp(-alpha * lengths_mm)


def _scene_buffers(scene: Scene):
    normal, axis_u, axis_v, front, back = film_basis(scene)
    geom = pack_film_geom(
        normal, axis_u, axis_v, front, back,
        0.5 * scene.film_width, 0.5 * scene.film_height, 0.5 * scene.film_thickness,
    )
    half = 0.5 * scene.cube_size
    cube = scene.cube()
    cube_box = np.array([
        cube[0] - half, cube[1] - half, cube[2] - half,
        cube[0] + half, cube[1] + half, cube[2] + half,
    ], dtype=np.float64)
    mirror = np.array([
        0.0, 0.0, 0.5 * scene.mirror_height,
        0.0, 1.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 0.0, 1.0,
        0.5 * scene.mirror_width, 0.5 * scene.mirror_height,
    ], dtype=np.float64)
    return geom, cube_box, mirror


def table_albedo(hx, hy):
    tile = 40.0
    checker = (np.floor(hx / tile) + np.floor(hy / tile)).astype(int) % 2
    base = np.where(checker == 0, 0.62, 0.46)
    return np.stack([base * 1.02, base * 0.98, base * 0.90], axis=1)


def render(scene: Scene) -> dict:
    started = time.perf_counter()
    wavelengths = np.linspace(scene.wavelength_start, scene.wavelength_stop, scene.wavelength_count)
    images = {key: np.zeros((scene.image_height, scene.image_width, 3)) for key in
              ("composite", "direct", "bare", "film", "film_front", "film_back", "through")}
    spectra = {key: np.zeros_like(wavelengths) for key in ("bare", "film", "through", "direct", "other")}
    delta = float(wavelengths[1] - wavelengths[0]) if len(wavelengths) > 1 else 1.0
    paint = cube_paint(wavelengths)
    illuminant = d65(wavelengths)
    bars = cie_xyz_bar(wavelengths)
    white_y = float(np.sum(illuminant * bars[:, 1]) * delta)
    scale = scene.exposure / max(white_y, 1e-6)

    b3_data = None
    if scene.film_preset == "b3":
        b3_report = b3_transmission_report()
        b3_status = b3_range_status(scene.wavelength_start, scene.wavelength_stop)
        b3_data = {**b3_report, **b3_status}
        if b3_data["exceeds_reliable_range"]:
            warnings.warn(b3_data["range_note"], UserWarning, stacklevel=2)

    origin, direction, camera, forward, right, up = camera_rays(scene)
    geom, cube_box, mirror = _scene_buffers(scene)
    light = scene.light()

    for index, wavelength in enumerate(wavelengths):
        n_film = float(pmma_n(wavelength))
        al_n, al_k = aluminum_nk(wavelength)
        alpha = bulk_alpha_per_mm(scene, float(wavelength), n_film)
        pixels, weights, lengths, crossings, kinds, shades, hx, hy, hz = trace_wavelength(
            origin, direction, geom, cube_box, mirror, light,
            n_film, float(al_n), float(al_k), alpha,
            int(scene.max_depth), 1e-5,
        )
        if pixels.size == 0:
            continue
        transmission = spectral_transmission(scene, float(wavelength), lengths, crossings)
        rows = pixels // scene.image_width
        cols = pixels % scene.image_width
        xyz_weight = bars[index] * delta * scale
        lamp = float(illuminant[index])

        for kind_id, key in ((0, "direct"), (1, "bare"), (2, "film"), (3, "through")):
            mask = kinds == kind_id
            if not mask.any():
                continue
            spectral = weights[mask] * transmission[mask] * shades[mask] * paint[index] * lamp
            spectra[key][index] += float(spectral.sum())
            rgb = (spectral[:, None] * xyz_weight[None, :]) @ XYZ_TO_SRGB.T
            np.add.at(images[key], (rows[mask], cols[mask]), rgb)
            np.add.at(images["composite"], (rows[mask], cols[mask]), rgb)
            if kind_id == 2:
                front_sub = crossings[mask] == 0.0
                if front_sub.any():
                    np.add.at(images["film_front"], (rows[mask][front_sub], cols[mask][front_sub]), rgb[front_sub])
                back_sub = ~front_sub
                if back_sub.any():
                    np.add.at(images["film_back"], (rows[mask][back_sub], cols[mask][back_sub]), rgb[back_sub])

        other = kinds == 6
        if other.any():
            spectral = weights[other] * transmission[other] * shades[other] * paint[index] * lamp
            spectra["other"][index] += float(spectral.sum())
            rgb = (spectral[:, None] * xyz_weight[None, :]) @ XYZ_TO_SRGB.T
            np.add.at(images["composite"], (rows[other], cols[other]), rgb)

        table = kinds == 4
        if table.any():
            albedo = table_albedo(hx[table], hy[table])
            spectral = (weights[table] * transmission[table] * shades[table] * lamp)[:, None] * albedo
            rgb = (spectral * xyz_weight[None, :]) @ XYZ_TO_SRGB.T
            np.add.at(images["composite"], (rows[table], cols[table]), rgb)

        sky = kinds == 5
        if sky.any():
            spectral = weights[sky] * shades[sky] * lamp
            rgb = (spectral[:, None] * xyz_weight[None, :] * np.array([0.92, 0.95, 1.0])) @ XYZ_TO_SRGB.T
            np.add.at(images["composite"], (rows[sky], cols[sky]), rgb)

    for image in images.values():
        np.clip(image, 0.0, None, out=image)
    peak = max(
        float(images["direct"].max()),
        float(images["bare"].max()),
        float(images["through"].max()),
        1e-6,
    )
    gain = 0.82 / peak
    for image in images.values():
        image *= gain
    # The table and the room can sit above the cube peak. Keep the display finite.
    np.clip(images["composite"], 0.0, 1.4, out=images["composite"])

    energy = {key: float(spectra[key].sum()) for key in spectra}
    markers = image_markers(scene, camera, forward, right, up)
    n550, k550 = aluminum_nk(550.0)
    material_info = {
        "n_450": float(pmma_n(450.0)),
        "n_650": float(pmma_n(650.0)),
        "mirror_r_550": float(aluminum_r(550.0)),
        "mirror_n_550": float(n550),
        "mirror_k_550": float(k550),
        "film_r_normal": float(((1.0 - float(pmma_n(550.0))) / (1.0 + float(pmma_n(550.0)))) ** 2),
    }
    if b3_data is not None:
        material_info["b3_data"] = b3_data
    return {
        "wavelength_nm": wavelengths.tolist(),
        "spectrum": {key: value.tolist() for key, value in spectra.items()},
        "energy": energy,
        "images": images,
        "markers": markers,
        "layout": layout_drawing(scene),
        "rays": chief_rays(scene),
        "material": material_info,
        "scene": asdict(scene),
        "render_ms": (time.perf_counter() - started) * 1000.0,
    }


def probe_pixel(scene: Scene, col: int, row: int) -> dict:
    """Spectrum of one camera pixel index (col, row), sampled at centre (col + 0.5, row + 0.5)."""
    col = int(np.clip(col, 0, scene.image_width - 1))
    row = int(np.clip(row, 0, scene.image_height - 1))
    wavelengths = np.linspace(scene.wavelength_start, scene.wavelength_stop, scene.wavelength_count)
    origin, direction, _, _, _, _ = camera_rays(scene)
    pixel = row * scene.image_width + col
    geom, cube_box, mirror = _scene_buffers(scene)
    light = scene.light()
    paint = cube_paint(wavelengths)
    illuminant = d65(wavelengths)
    spectra = {key: [] for key in ("direct", "bare", "film", "through", "other", "table")}
    one_o = origin[pixel:pixel + 1]
    one_d = direction[pixel:pixel + 1]
    for index, wavelength in enumerate(wavelengths):
        n_film = float(pmma_n(wavelength))
        al_n, al_k = aluminum_nk(wavelength)
        alpha = bulk_alpha_per_mm(scene, float(wavelength), n_film)
        pixels, weights, lengths, crossings, kinds, shades, hx, hy, hz = trace_wavelength(
            one_o, one_d, geom, cube_box, mirror, light,
            n_film, float(al_n), float(al_k), alpha,
            int(scene.max_depth), 1e-5,
        )
        transmission = spectral_transmission(scene, float(wavelength), lengths, crossings) if pixels.size else np.zeros(0)
        lamp = float(illuminant[index])
        for kind_id, key in ((0, "direct"), (1, "bare"), (2, "film"), (3, "through"), (6, "other")):
            mask = kinds == kind_id
            value = float(np.sum(weights[mask] * transmission[mask] * shades[mask] * paint[index] * lamp)) if mask.any() else 0.0
            spectra[key].append(value)
        table = kinds == 4
        if table.any():
            albedo = float(table_albedo(hx[table], hy[table])[:, 1].mean())
            spectra["table"].append(float(np.sum(weights[table] * transmission[table] * shades[table] * lamp * albedo)))
        else:
            spectra["table"].append(0.0)
    return {
        "col": col,
        "row": row,
        "pixel_center": [col + 0.5, row + 0.5],
        "wavelength_nm": wavelengths.tolist(),
        "spectrum": spectra,
    }


def _project(point, camera, forward, right, up, scene: Scene):
    pixel = project_point(point, scene, (camera, forward, right, up))
    return None if pixel is None else pixel.tolist()


def _ray_plane_hit(origin, direction, plane_point, normal) -> float | None:
    denom = float(np.dot(direction, normal))
    if abs(denom) < GEOM_EPS:
        return None
    t = float(np.dot(plane_point - origin, normal) / denom)
    if t <= GEOM_EPS:
        return None
    return t


def _inside_mirror_aperture(hit, scene: Scene) -> bool:
    return abs(float(hit[0])) <= 0.5 * scene.mirror_width and 0.0 <= float(hit[2]) <= scene.mirror_height


def _inside_film_aperture(hit, scene: Scene) -> bool:
    _, axis_u, axis_v, front, _ = film_basis(scene)
    local = hit - front
    return abs(float(np.dot(local, axis_u))) <= 0.5 * scene.film_width and abs(float(np.dot(local, axis_v))) <= 0.5 * scene.film_height


def image_markers(scene: Scene, camera, forward, right, up) -> dict:
    basis = (camera, forward, right, up)
    cube = scene.cube()
    mirror_virtual = np.array([cube[0], -cube[1], cube[2]])
    normal, _, _, front, _ = film_basis(scene)
    film_virtual = cube - 2.0 * np.dot(cube - front, normal) * normal

    cube_px = _project(cube, camera, forward, right, up, scene) if cube[1] > 0.0 else None

    mirror_px = None
    if cube[1] > 0.0 and camera[1] > 0.0:
        vec = mirror_virtual - camera
        dist = float(np.linalg.norm(vec))
        if dist > GEOM_EPS:
            d = vec / dist
            t_m = _ray_plane_hit(camera, d, np.zeros(3), np.array([0.0, 1.0, 0.0]))
            if t_m is not None and t_m < dist and _inside_mirror_aperture(camera + t_m * d, scene):
                mirror_px = _project(mirror_virtual, camera, forward, right, up, scene)

    film_px = None
    if (
        cube[1] > 0.0
        and float(np.dot(camera - front, normal)) > 0.0
        and float(np.dot(cube - front, normal)) > 0.0
    ):
        vec = film_virtual - camera
        dist = float(np.linalg.norm(vec))
        if dist > GEOM_EPS:
            d = vec / dist
            t_f = _ray_plane_hit(camera, d, front, normal)
            if t_f is not None and t_f < dist and _inside_film_aperture(camera + t_f * d, scene):
                film_px = _project(film_virtual, camera, forward, right, up, scene)

    separation = None
    if mirror_px and film_px:
        separation = float(np.hypot(mirror_px[0] - film_px[0], mirror_px[1] - film_px[1]))
    return {
        "mirror": mirror_px,
        "film": film_px,
        "cube": cube_px,
        "separation_px": separation,
        "cube_angular_px": _cube_pixels(scene, camera, forward),
        "pixel_coord": "continuous",
        "pixel_center_offset": 0.5,
        "camera_mode": scene.camera_mode,
        "look_at": scene.camera_look_at().tolist(),
    }


def _cube_pixels(scene, camera, forward) -> float:
    distance = np.linalg.norm(scene.cube() - camera)
    half_h = np.tan(np.radians(scene.fov_deg) * 0.5)
    return float(scene.cube_size / distance / (2 * half_h) * scene.image_height)


def layout_drawing(scene: Scene) -> dict:
    normal, axis_u, axis_v, front, back = film_basis(scene)
    half_u = 0.5 * scene.film_width
    half_v = 0.5 * scene.film_height
    corners = []
    for face in (front, back):
        for su in (-1.0, 1.0):
            for sv in (-1.0, 1.0):
                corners.append((face + axis_u * su * half_u + axis_v * sv * half_v).tolist())
    cube = scene.cube()
    half_c = 0.5 * scene.cube_size
    return {
        "camera": scene.camera().tolist(),
        "light": scene.light().tolist(),
        "cube": cube.tolist(),
        "cube_size": scene.cube_size,
        "mirror": [-0.5 * scene.mirror_width, 0.5 * scene.mirror_width],
        "mirror_height": scene.mirror_height,
        "film": [(front - axis_u * half_u).tolist(), (front + axis_u * half_u).tolist()],
        "film_back": [(back - axis_u * half_u).tolist(), (back + axis_u * half_u).tolist()],
        "film_corners": corners,
        "normal": normal.tolist(),
        "cube_box": [
            cube[0] - half_c, cube[1] - half_c, cube[2] - half_c,
            cube[0] + half_c, cube[1] + half_c, cube[2] + half_c,
        ],
    }


def srgb_u8(linear: np.ndarray) -> np.ndarray:
    scaled = np.clip(linear, 0.0, 1.0)
    encoded = np.where(
        scaled <= 0.0031308,
        scaled * 12.92,
        1.055 * np.power(np.maximum(scaled, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(encoded * 255.0, 0, 255).astype(np.uint8)


def chief_rays(scene: Scene) -> dict:
    """Centre rays for the layout drawings: mirror return, film return, and the transmit return."""
    camera = scene.camera()
    cube = scene.cube()
    mirror_virtual = np.array([cube[0], -cube[1], cube[2]])
    normal, _, _, front, _ = film_basis(scene)
    film_virtual = cube - 2.0 * np.dot(cube - front, normal) * normal
    mirror_dir = unit(mirror_virtual - camera)
    film_dir = unit(film_virtual - camera)
    mirror_poly = _trace_polyline(scene, camera, mirror_dir, mode="mirror")
    through_poly = _trace_polyline(scene, camera, mirror_dir, mode="through")
    # Draw the transmit return only when that centre ray actually meets the film.
    if len(through_poly) < 4:
        through_poly = []
    return {
        "mirror": mirror_poly,
        "film": _trace_polyline(scene, camera, film_dir, mode="film"),
        "through": through_poly,
    }


def _trace_polyline(scene: Scene, origin: np.ndarray, direction: np.ndarray, mode: str) -> list:
    normal, axis_u, axis_v, front, back = film_basis(scene)
    half_u = 0.5 * scene.film_width
    half_v = 0.5 * scene.film_height
    half_t = 0.5 * scene.film_thickness
    center = 0.5 * (front + back)
    n_film = float(pmma_n(550.0))
    points = [origin.tolist()]
    inside = False
    film_events = 0
    for _ in range(10):
        o = origin[None, :]
        d = direction[None, :]
        candidates = [
            ("film", float(_plane_hit(o, d, front, normal, axis_u, axis_v, half_u, half_v)[0]), normal),
            ("film", float(_plane_hit(o, d, back, normal, axis_u, axis_v, half_u, half_v)[0]), normal),
            ("film", float(_plane_hit(o, d, center + axis_u * half_u, axis_u, axis_v, normal, half_v, half_t)[0]), axis_u),
            ("film", float(_plane_hit(o, d, center - axis_u * half_u, -axis_u, axis_v, normal, half_v, half_t)[0]), -axis_u),
            ("film", float(_plane_hit(o, d, center + axis_v * half_v, axis_v, axis_u, normal, half_u, half_t)[0]), axis_v),
            ("film", float(_plane_hit(o, d, center - axis_v * half_v, -axis_v, axis_u, normal, half_u, half_t)[0]), -axis_v),
            ("mirror", float(_plane_hit(o, d, np.array([0.0, 0.0, 0.5 * scene.mirror_height]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.5 * scene.mirror_width, 0.5 * scene.mirror_height)[0]), np.array([0.0, 1.0, 0.0])),
            ("cube", float(_cube_hit(o, d, scene)[0]), None),
        ]
        name, t, hit_normal = min(candidates, key=lambda item: item[1])
        if not np.isfinite(t):
            points.append((origin + direction * 80.0).tolist())
            break
        origin = origin + direction * t
        points.append(origin.tolist())
        if name == "cube":
            break
        if name == "mirror":
            if mode == "film":
                break
            direction = unit(_reflect(direction, hit_normal))
            origin = origin + direction * EPS
            continue
        facing = hit_normal if np.dot(direction, hit_normal) < 0 else -hit_normal
        n1, n2 = (n_film, 1.0) if inside else (1.0, n_film)
        transmitted, tir, _, _ = _refract(direction[None, :], facing[None, :], np.array([n1]), np.array([n2]))
        film_events += 1
        if mode == "mirror":
            # The bare-mirror drawing is only valid while that ray misses the film.
            break
        if mode == "film":
            reflect_here = True
        else:
            reflect_here = bool(tir[0])
        if reflect_here:
            direction = unit(_reflect(direction, facing))
        else:
            direction = transmitted[0]
            inside = not inside
        origin = origin + direction * EPS
    return points


def default_scene() -> Scene:
    scene = Scene()
    return aim_film(scene)


# Re-export material helpers used by older checks and the page readout.
__all__ = [
    "Scene",
    "aim_film",
    "camera_basis",
    "camera_rays",
    "default_scene",
    "project_point",
    "render",
    "probe_pixel",
    "srgb_u8",
    "pmma_n",
    "aluminum_r",
]
