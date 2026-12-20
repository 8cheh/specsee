"""Tilted polymer film standing off a bare mirror, traced in Optiland.

The film is separated from the mirror and turned, so one object point
reaches the camera along two directions:

- reflection from the bare mirror, which stays put when the film turns
- reflection from the film surface, which moves when the film turns

The film is a 1 mm polymer slab. Its two faces are parallel, so the front
and back reflections land on nearly the same pixels and read as one film
image. A ray that goes through the slab, hits the mirror, and comes back
is kept as its own path; in this layout that ray misses the cube.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.base import BaseMaterial
from optiland.nonsequential import IrradianceDetectorConfig, NSQScene, Spectrum
from optiland.nonsequential.components.geometry.analytic.plane import FinitePlaneGeometry
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.components.refractive import RefractiveComponent
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.materials.nsq_material import NSQMaterial, VACUUM
from optiland.nonsequential.sources.configs import PointSourceConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "optical_model_output" / "optiland_tilted_film.png"

# Optiland frame: x lateral, y height, z distance in front of the mirror.
MIRROR_WIDTH = 300.0
MIRROR_HEIGHT = 400.0
FILM_THICKNESS = 1.0
FILM_SIZE = 44.0
BARE_REFLECTANCE = 0.965
CAMERA = np.array([0.0, 450.0, 600.0])
CUBE_CENTER = np.array([0.0, 125.0, 180.0])
CUBE_SIZE = 22.0
# Film hit points, chosen so the cube reflects from the film into the camera.
# The mirror hit of the cube stays at (0, 200, 0).
FILM_HITS = (
    np.array([-55.0, 210.0, 45.0]),
    np.array([-28.0, 210.0, 45.0]),
)


class PolymerFilm(BaseMaterial):
    """n = 1.50. Extinction rises toward the red, so a double pass changes color."""

    def _calculate_n(self, wavelength, **kwargs):
        return 1.50

    def _calculate_k(self, wavelength, **kwargs):
        slope = (2.8e-4 - 8.0e-5) / (0.65 - 0.45)
        return 8.0e-5 + slope * (wavelength - 0.45)


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def film_normal(hit: np.ndarray) -> np.ndarray:
    """Normal that sends the cube center from this film point into the camera."""
    toward_cube = unit(CUBE_CENTER - hit)
    toward_camera = unit(CAMERA - hit)
    return unit(toward_cube + toward_camera)


def look_at(origin: np.ndarray, target: np.ndarray) -> CoordinateSystem:
    """Coordinate system whose local +z points from origin toward target."""
    forward = unit(target - origin)
    up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(up, forward)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    rotation = np.column_stack([right, up, forward])
    rx, ry, rz = Rotation.from_matrix(rotation).as_euler("xyz")
    return CoordinateSystem(
        x=float(origin[0]), y=float(origin[1]), z=float(origin[2]),
        rx=float(rx), ry=float(ry), rz=float(rz),
    )


def camera_basis(origin: np.ndarray, target: np.ndarray):
    forward = unit(target - origin)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return forward, right, up


def red_paint(wavelength_nm: np.ndarray) -> np.ndarray:
    return 0.02 + 0.90 / (1.0 + np.exp(-(wavelength_nm - 620.0) / 12.0))


def assemble(film_hit: np.ndarray, aim: np.ndarray, half_angle_deg: float) -> NSQScene:
    scene = NSQScene()
    # One branch per hit. The film image is only a few percent, so the
    # reflect branch is sampled at 1/2 and reweighted; the expectation is unchanged.
    scene.sampling_policy = SamplingPolicy(split_depth=0, reflect_prob=0.5)
    wavelengths = np.linspace(0.45, 0.68, 24)
    spectrum = Spectrum(wavelengths=wavelengths, weights=np.ones_like(wavelengths))
    scene.add_source(
        "camera",
        look_at(CAMERA, aim),
        PointSourceConfig(spectrum=spectrum, total_flux=1.0, half_angle_deg=half_angle_deg),
    )
    scene.add_component(
        "bare_metal",
        ReflectiveComponent(
            CoordinateSystem(x=0.0, y=MIRROR_HEIGHT / 2.0, z=0.0),
            FinitePlaneGeometry(width=MIRROR_WIDTH, height=MIRROR_HEIGHT),
            BARE_REFLECTANCE,
            name="bare_metal",
        ),
    )
    polymer = NSQMaterial(optiland_material=PolymerFilm())
    normal = film_normal(film_hit)
    half = 0.5 * FILM_THICKNESS
    # Local +z points toward the camera. Front face: polymer behind, air in front.
    front = film_hit + normal * half
    back = film_hit - normal * half
    scene.add_component(
        "film_front",
        RefractiveComponent(
            look_at(front, front + normal),
            FinitePlaneGeometry(width=FILM_SIZE, height=FILM_SIZE),
            polymer,
            VACUUM,
            name="film_front",
        ),
    )
    scene.add_component(
        "film_back",
        RefractiveComponent(
            look_at(back, back + normal),
            FinitePlaneGeometry(width=FILM_SIZE, height=FILM_SIZE),
            VACUUM,
            polymer,
            name="film_back",
        ),
    )
    scene.add_detector(
        "cube",
        CoordinateSystem(
            x=float(CUBE_CENTER[0]), y=float(CUBE_CENTER[1]), z=float(CUBE_CENTER[2])
        ),
        IrradianceDetectorConfig(
            width=CUBE_SIZE, height=CUBE_SIZE, num_pixels_x=8, num_pixels_y=8, absorb=True
        ),
    )
    scene.detector_registry.get("cube").name = "cube"
    return scene


def classify(names: set[str]) -> str | None:
    film = "film_front" in names or "film_back" in names
    mirror = "bare_metal" in names
    if film and mirror:
        return "return"
    if film:
        return "front"
    if mirror:
        return "bare"
    return None


def accumulate(events: np.ndarray, right, up, half_angle_deg: float, pixels: int):
    order = np.argsort(events["ray_id"], kind="mergesort")
    events = events[order]
    ray_ids = events["ray_id"]
    breaks = np.flatnonzero(np.diff(ray_ids)) + 1
    starts = np.r_[0, breaks]
    stops = np.r_[breaks, len(events)]
    labels = ("bare", "front", "return")
    images = {label: np.zeros((pixels, pixels, 3), dtype=np.float64) for label in labels}
    counts = {label: 0 for label in labels}
    weights = {label: 0.0 for label in labels}
    scale = np.sin(np.radians(half_angle_deg))
    sensor = {"r": (605.0, 42.0), "g": (545.0, 36.0), "b": (450.0, 28.0)}

    def channel(wavelength_nm: float, center: float, sigma: float) -> float:
        return float(np.exp(-0.5 * ((wavelength_nm - center) / sigma) ** 2))

    surfaces = ("film_front", "film_back", "bare_metal")
    for start, stop in zip(starts, stops):
        group = events[start:stop]
        names = set(group["component_name"])
        kind = classify(names)
        if kind is None or "cube" not in names:
            continue
        surface = group[np.isin(group["component_name"], surfaces)]
        cube_hits = group[group["component_name"] == "cube"]
        if len(surface) == 0 or len(cube_hits) == 0:
            continue
        first = surface[int(np.argmin(surface["bounce"]))]
        position = np.array([first["x"], first["y"], first["z"]], dtype=float)
        direction = unit(position - CAMERA)
        horizontal = float(np.dot(direction, right))
        vertical = float(np.dot(direction, up))
        column = int((horizontal / scale * 0.5 + 0.5) * pixels)
        row = int((0.5 - vertical / scale * 0.5) * pixels)
        if not (0 <= column < pixels and 0 <= row < pixels):
            continue
        arrival = cube_hits[int(np.argmax(cube_hits["flux"]))]
        wavelength_nm = float(arrival["wavelength"]) * 1000.0
        weight = float(arrival["flux"]) * float(red_paint(np.array([wavelength_nm]))[0])
        color = np.array([
            weight * channel(wavelength_nm, *sensor["r"]),
            weight * channel(wavelength_nm, *sensor["g"]),
            weight * channel(wavelength_nm, *sensor["b"]),
        ])
        images[kind][row, column] += color
        counts[kind] += 1
        weights[kind] += weight
    return images, counts, weights


def srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, None)
    encoded = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(np.maximum(linear, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(encoded, 0.0, 1.0)


def use_chinese_font() -> None:
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.exists():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def show(frames: list[tuple[str, dict[str, np.ndarray], dict[str, int]]], path: Path) -> None:
    use_chinese_font()
    figure, axes = plt.subplots(2, len(frames), figsize=(5.2 * len(frames), 8.2))
    if len(frames) == 1:
        axes = np.array(axes).reshape(2, 1)
    peak = 1e-12
    for _, images, _ in frames:
        combined = images["bare"] + images["front"] + images["return"]
        peak = max(peak, float(combined.max()))
    for column, (title, images, counts) in enumerate(frames):
        combined = images["bare"] + images["front"] + images["return"]
        axes[0, column].imshow(srgb(combined / peak), origin="upper")
        axes[0, column].set_title(
            f"{title}\n同一亮度  裸镜 {counts['bare']}  薄膜 {counts['front']}"
        )
        own = float(combined.max()) or 1.0
        axes[1, column].imshow(srgb(combined / own), origin="upper")
        axes[1, column].set_title("较暗的是薄膜像，较亮的是裸镜像")
        for row in (0, 1):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    figure.suptitle("薄膜离开镜子并倾斜：同一帧里两个像。薄膜转过去，薄膜像移动，裸镜像不动")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def trace_one(film_hit: np.ndarray, aim: np.ndarray, half_angle: float, pixels: int):
    scene = assemble(film_hit, aim, half_angle)
    result = scene.trace(num_rays=80_000, max_depth=10, seed=7, record_paths=True)
    print(result.report())
    _, right, up = camera_basis(CAMERA, aim)
    images, counts, weights = accumulate(
        result.ray_paths["events"], right, up, half_angle, pixels
    )
    print(f"film hit {film_hit} counts {counts} weights {weights}")
    return images, counts, weights


def main() -> None:
    # Same camera aim and field for both film angles, so a shift of the
    # film image is a shift on the sensor.
    aim_point = 0.5 * (np.array([0.0, 200.0, 0.0]) + FILM_HITS[0])
    aim = CAMERA + unit(aim_point - CAMERA) * 650.0
    half_angle = 6.5
    pixels = 180
    frames = []
    for index, film_hit in enumerate(FILM_HITS):
        images, counts, _ = trace_one(film_hit, aim, half_angle, pixels)
        frames.append((f"薄膜位置 {index + 1}", images, counts))
    show(frames, OUT)
    print(f"image {OUT}")


if __name__ == "__main__":
    main()
