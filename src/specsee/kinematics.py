"""Forward and inverse image motion for a fixed camera.

Model scope
-----------
The closed-form forward and inverse equations treat the object as a **point**
(at the cube centre) and treat the film image as the **front-face planar
reflection** only. In the 3D ray-traced render, the cube has finite volume
(default 20 x 20 x 20 mm) and the polymer slab has finite thickness (creating
a secondary, slightly shifted back-face reflection). Use
``extract_rendered_pixels`` when recovering point-model pixel coordinates from
rendered per-path images.

The transmit-return through a finite plate is not used for the inverse,
because a thick plate does not form one virtual point independent of the
camera ray.

Camera pose
-----------
The camera pose stays fixed during motion (``scene.fixed_look_at()`` or an
explicit ``look_at``). A moving look-at point would drag the mirror image back
to the centre and hide the motion derived here. ``motion_inverse`` never reads
the scene's current cube position to guess the camera aim point.

Pixel coordinate convention
---------------------------
Continuous image coordinates ``(u, v)`` lie in ``[0, W] x [0, H]`` with origin
at the top-left corner of pixel ``(0, 0)``. Raster pixel index ``(col, row)``
(integers ``0 <= col < W``, ``0 <= row < H``) is sampled at its centre
``(col + 0.5, row + 0.5)``. Pass ``pixel_coord="index"`` when supplying integer
raster pixel indices so they are shifted by ``(+0.5, +0.5)`` to match
``specsee.tracer.camera_rays``.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from specsee.materials import pmma_n
from specsee.tracer import (
    Scene,
    _inside_film_aperture,
    _inside_mirror_aperture,
    _ray_plane_hit,
    camera_basis as _tracer_camera_basis,
    default_scene,
    film_basis,
    project_point,
    unit,
)

EPS = 1e-9
VALID_PIXEL_COORDS = {"continuous", "index"}


def reflect_point(point, plane_point, normal) -> np.ndarray:
    normal = unit(np.asarray(normal, dtype=float))
    point = np.asarray(point, dtype=float)
    plane_point = np.asarray(plane_point, dtype=float)
    return point - 2.0 * np.dot(point - plane_point, normal) * normal


def householder(normal) -> np.ndarray:
    normal = unit(np.asarray(normal, dtype=float))
    return np.eye(3) - 2.0 * np.outer(normal, normal)


def mirror_image(point) -> np.ndarray:
    point = np.asarray(point, dtype=float)
    return np.array([point[0], -point[1], point[2]], dtype=float)


def film_image(point, scene: Scene) -> np.ndarray:
    """Front-face planar reflection virtual image of a point object."""
    normal, _, _, front, _ = film_basis(scene)
    return reflect_point(point, front, normal)


def film_back_image(point, scene: Scene, wavelength_nm: float = 550.0) -> np.ndarray:
    """Approximate paraxial back-face virtual image of a point object.

    Accounting for refraction through the slab of thickness ``t`` and index
    ``n``, the apparent reflecting plane lies at optical depth ``t / n`` behind
    the front face along ``-normal``.
    """
    normal, _, _, front, _ = film_basis(scene)
    n_film = float(pmma_n(wavelength_nm))
    effective_back = front - (scene.film_thickness / max(n_film, 1e-6)) * normal
    return reflect_point(point, effective_back, normal)


def camera_basis(scene: Scene, look_at=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if look_at is None:
        look_at = _resolve_fixed_look_at(scene, None)
    return _tracer_camera_basis(scene, look_at=look_at)


def pixel_index_to_continuous(pixel) -> np.ndarray:
    """Convert raster pixel index (col, row) to its continuous centre (col + 0.5, row + 0.5)."""
    return np.array([float(pixel[0]) + 0.5, float(pixel[1]) + 0.5], dtype=float)


def continuous_to_pixel_index(pixel) -> np.ndarray:
    """Convert continuous pixel coordinate (u, v) to enclosing integer raster index."""
    return np.array([int(np.floor(float(pixel[0]))), int(np.floor(float(pixel[1])))], dtype=int)


def _as_continuous_pixel(pixel, pixel_coord: str = "continuous") -> tuple[float, float]:
    if pixel_coord not in VALID_PIXEL_COORDS:
        raise ValueError(f"pixel_coord 必须是 'continuous' 或 'index'，收到 {pixel_coord!r}")
    col, row = float(pixel[0]), float(pixel[1])
    if not (np.isfinite(col) and np.isfinite(row)):
        raise ValueError("像素坐标必须是有限数值")
    if pixel_coord == "index":
        col += 0.5
        row += 0.5
    return col, row


def pixel_direction(pixel, scene: Scene, basis, *, pixel_coord: str = "continuous") -> np.ndarray:
    """Unit camera ray direction for a pixel.

    Parameters
    ----------
    pixel_coord:
        ``"continuous"`` (default) interprets ``pixel`` as ``(u, v)`` in
        ``[0, W] x [0, H]`` where pixel ``i`` has centre ``i + 0.5``.
        ``"index"`` interprets ``pixel`` as integer raster index ``(col, row)``
        and adds ``(+0.5, +0.5)`` so the ray matches ``camera_rays``.
    """
    _, forward, right, up = basis
    col, row = _as_continuous_pixel(pixel, pixel_coord)
    half_h = np.tan(np.radians(scene.fov_deg) * 0.5)
    half_w = half_h * scene.image_width / scene.image_height
    x = (col / scene.image_width - 0.5) * 2.0 * half_w
    y = (0.5 - row / scene.image_height) * 2.0 * half_h
    return unit(forward + x * right + y * up)


def object_point(x: float, y: float, scene: Scene) -> np.ndarray:
    return np.array([x, y, scene.cube_z], dtype=float)


def image_points(point, scene: Scene) -> dict:
    point = np.asarray(point, dtype=float)
    return {
        "direct": point,
        "bare": mirror_image(point),
        "film": film_image(point, scene),
    }


def _plane_hit(origin, direction, plane_point, normal) -> float | None:
    return _ray_plane_hit(origin, direction, plane_point, normal)


def _inside_mirror(hit, scene: Scene) -> bool:
    return _inside_mirror_aperture(hit, scene)


def _inside_film(hit, scene: Scene) -> bool:
    return _inside_film_aperture(hit, scene)


def _resolve_fixed_look_at(scene: Scene, look_at) -> np.ndarray:
    if look_at is not None:
        return np.asarray(look_at, dtype=float)
    if scene.camera_mode != "fixed":
        raise ValueError("当前场景不是固定相机模式，请显式传入观测时的相机瞄准点 look_at")
    return scene.fixed_look_at()


def check_image_visibility(point, kind: str, scene: Scene, basis) -> dict:
    """Project one image family while enforcing finite-aperture and side checks."""
    point = np.asarray(point, dtype=float)
    camera = basis[0]
    if point[1] <= 0.0:
        return {"visible": False, "pixel": None, "virtual": None, "hit": None, "reason": "物体不在镜前"}

    if kind == "direct":
        pixel = project_point(point, scene, basis)
        if pixel is None:
            return {"visible": False, "pixel": None, "virtual": point.tolist(), "hit": None, "reason": "直视点不在相机前方"}
        return {"visible": True, "pixel": pixel.tolist(), "virtual": point.tolist(), "hit": point.tolist(), "reason": None}

    if kind == "bare":
        virtual = mirror_image(point)
        if camera[1] <= 0.0:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "相机不在镜前"}
        vec = virtual - camera
        dist = float(np.linalg.norm(vec))
        if dist <= EPS:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "裸镜虚像与相机重合"}
        direction = vec / dist
        t_mirror = _plane_hit(camera, direction, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        if t_mirror is None or t_mirror >= dist:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "裸镜光线没有打到镜面"}
        hit = camera + t_mirror * direction
        if not _inside_mirror(hit, scene):
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": "裸镜交点落在镜面之外"}
        pixel = project_point(virtual, scene, basis)
        if pixel is None:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": "裸镜虚像不在相机前方"}
        return {"visible": True, "pixel": pixel.tolist(), "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": None}

    if kind == "film":
        normal, _, _, front, _ = film_basis(scene)
        virtual = film_image(point, scene)
        if float(np.dot(camera - front, normal)) <= 0.0 or float(np.dot(point - front, normal)) <= 0.0:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "物体或相机不在薄膜正面一侧"}
        vec = virtual - camera
        dist = float(np.linalg.norm(vec))
        if dist <= EPS:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "薄膜虚像与相机重合"}
        direction = vec / dist
        t_film = _plane_hit(camera, direction, front, normal)
        if t_film is None or t_film >= dist:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": None, "reason": "薄膜光线没有打到薄膜正面"}
        hit = camera + t_film * direction
        if not _inside_film(hit, scene):
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": "薄膜交点落在薄膜之外"}
        pixel = project_point(virtual, scene, basis)
        if pixel is None:
            return {"visible": False, "pixel": None, "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": "薄膜虚像不在相机前方"}
        return {"visible": True, "pixel": pixel.tolist(), "virtual": virtual.tolist(), "hit": hit.tolist(), "reason": None}

    raise ValueError(f"未知像的种类：{kind!r}")


def predict_images(x: float, y: float, scene: Scene, basis) -> dict:
    """Predict visible point-model image pixels (continuous coordinates) with aperture checks."""
    point = object_point(x, y, scene)
    virtuals = image_points(point, scene)
    pixels = {}
    visible = {}
    reasons = {}
    hits = {}
    for key in ("direct", "bare", "film"):
        checked = check_image_visibility(point, key, scene, basis)
        pixels[key] = checked["pixel"]
        visible[key] = checked["visible"]
        reasons[key] = checked["reason"]
        hits[key] = checked["hit"]
    return {
        "object": point.tolist(),
        "virtual": {k: v.tolist() for k, v in virtuals.items()},
        "pixel": pixels,
        "visible": visible,
        "visibility_reason": reasons,
        "aperture_hit": hits,
        "pixel_coord": "continuous",
        "model": "point_object_front_film",
    }


def invert_direct(pixel, scene: Scene, basis, z: float | None = None, *, pixel_coord: str = "continuous") -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis, pixel_coord=pixel_coord)
    if abs(direction[2]) < EPS:
        return {"ok": False, "reason": "直视光线与高度平面平行"}
    t = (z - camera[2]) / direction[2]
    if t <= EPS:
        return {"ok": False, "reason": "直视交点不在相机前方"}
    point = camera + t * direction
    if point[1] <= 0.0:
        return {"ok": False, "reason": "直视交点不在镜前"}
    return {"ok": True, "object": point.tolist(), "ray_hit": point.tolist()}


def invert_bare(pixel, scene: Scene, basis, z: float | None = None, *, pixel_coord: str = "continuous") -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis, pixel_coord=pixel_coord)
    t_mirror = _plane_hit(camera, direction, np.zeros(3), np.array([0.0, 1.0, 0.0]))
    if t_mirror is None:
        return {"ok": False, "reason": "裸镜光线没有打到镜面"}
    hit = camera + t_mirror * direction
    if not _inside_mirror(hit, scene):
        return {"ok": False, "reason": "裸镜交点落在镜面之外"}
    if abs(direction[2]) < EPS:
        return {"ok": False, "reason": "裸镜虚像光线与高度平面平行"}
    t = (z - camera[2]) / direction[2]
    if t <= t_mirror:
        return {"ok": False, "reason": "裸镜虚像不在镜面之后"}
    virtual = camera + t * direction
    if virtual[1] >= 0.0:
        return {"ok": False, "reason": "裸镜虚像没有落到镜后"}
    point = mirror_image(virtual)
    return {"ok": True, "object": point.tolist(), "virtual": virtual.tolist(), "hit": hit.tolist()}


def invert_film(pixel, scene: Scene, basis, z: float | None = None, *, pixel_coord: str = "continuous") -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis, pixel_coord=pixel_coord)
    normal, _, _, front, _ = film_basis(scene)
    if float(np.dot(camera - front, normal)) <= 0.0:
        return {"ok": False, "reason": "相机不在薄膜正面一侧"}
    t_film = _plane_hit(camera, direction, front, normal)
    if t_film is None:
        return {"ok": False, "reason": "薄膜光线没有打到薄膜正面"}
    hit = camera + t_film * direction
    if not _inside_film(hit, scene):
        return {"ok": False, "reason": "薄膜交点落在薄膜之外"}
    # P_f = C + s d, P = R(P_f), and P_z = z. Reflection is affine, so s is unique.
    denom = direction[2] - 2.0 * float(np.dot(direction, normal)) * normal[2]
    numer = z - camera[2] + 2.0 * float(np.dot(camera - front, normal)) * normal[2]
    if abs(denom) < EPS:
        return {"ok": False, "reason": "薄膜反射后的高度不随视线变化"}
    s = numer / denom
    if s <= t_film:
        return {"ok": False, "reason": "薄膜虚像不在薄膜之后"}
    virtual = camera + s * direction
    point = reflect_point(virtual, front, normal)
    if point[1] <= 0.0:
        return {"ok": False, "reason": "薄膜反演点不在镜前"}
    if float(np.dot(point - front, normal)) <= 0.0:
        return {"ok": False, "reason": "物体与相机不在薄膜正面同侧"}
    return {"ok": True, "object": point.tolist(), "virtual": virtual.tolist(), "hit": hit.tolist()}


def _reflect_direction(direction, normal) -> np.ndarray:
    normal = unit(np.asarray(normal, dtype=float))
    return unit(direction - 2.0 * np.dot(direction, normal) * normal)


def object_ray(pixel, kind: str, scene: Scene, basis, *, pixel_coord: str = "continuous") -> dict:
    """Ray, after the named reflection, on which the point object must lie."""
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis, pixel_coord=pixel_coord)
    if kind == "direct":
        return {"ok": True, "origin": camera, "direction": direction}
    if kind == "bare":
        t = _plane_hit(camera, direction, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        if t is None:
            return {"ok": False, "reason": "裸镜光线没有打到镜面"}
        hit = camera + t * direction
        if not _inside_mirror(hit, scene):
            return {"ok": False, "reason": "裸镜交点落在镜面之外"}
        reflected = _reflect_direction(direction, np.array([0.0, 1.0, 0.0]))
        return {"ok": True, "origin": hit, "direction": reflected, "hit": hit}
    if kind == "film":
        normal, _, _, front, _ = film_basis(scene)
        if float(np.dot(camera - front, normal)) <= 0.0:
            return {"ok": False, "reason": "相机不在薄膜正面一侧"}
        t = _plane_hit(camera, direction, front, normal)
        if t is None:
            return {"ok": False, "reason": "薄膜光线没有打到薄膜正面"}
        hit = camera + t * direction
        if not _inside_film(hit, scene):
            return {"ok": False, "reason": "薄膜交点落在薄膜之外"}
        reflected = _reflect_direction(direction, normal)
        return {"ok": True, "origin": hit, "direction": reflected, "hit": hit}
    return {"ok": False, "reason": "未知像的种类"}


def closest_point(origin_a, direction_a, origin_b, direction_b) -> dict:
    """Midpoint of the common perpendicular of two lines, and the gap."""
    origin_a = np.asarray(origin_a, dtype=float)
    origin_b = np.asarray(origin_b, dtype=float)
    direction_a = unit(np.asarray(direction_a, dtype=float))
    direction_b = unit(np.asarray(direction_b, dtype=float))
    offset = origin_a - origin_b
    aa = float(np.dot(direction_a, direction_a))
    bb = float(np.dot(direction_b, direction_b))
    ab = float(np.dot(direction_a, direction_b))
    rhs_a = float(np.dot(direction_a, offset))
    rhs_b = float(np.dot(direction_b, offset))
    denom = aa * bb - ab * ab
    if abs(denom) < 1e-12:
        return {"ok": False, "reason": "两条反演光线平行"}
    t = (ab * rhs_b - bb * rhs_a) / denom
    s = (aa * rhs_b - ab * rhs_a) / denom
    if t <= EPS or s <= EPS:
        return {"ok": False, "reason": "交会点不在反射光线的前方"}
    point_a = origin_a + t * direction_a
    point_b = origin_b + s * direction_b
    gap = float(np.linalg.norm(point_a - point_b))
    point = 0.5 * (point_a + point_b)
    return {"ok": True, "object": point.tolist(), "gap_mm": gap}


def invert_pair(
    pixel_a,
    kind_a: str,
    pixel_b,
    kind_b: str,
    scene: Scene,
    basis,
    gap_tol_mm: float = 1.0,
    *,
    pixel_coord: str = "continuous",
) -> dict:
    if not np.isfinite(gap_tol_mm) or gap_tol_mm <= 0.0:
        raise ValueError("gap_tol_mm 必须是正数")
    ray_a = object_ray(pixel_a, kind_a, scene, basis, pixel_coord=pixel_coord)
    ray_b = object_ray(pixel_b, kind_b, scene, basis, pixel_coord=pixel_coord)
    if not ray_a["ok"]:
        return ray_a
    if not ray_b["ok"]:
        return ray_b
    found = closest_point(ray_a["origin"], ray_a["direction"], ray_b["origin"], ray_b["direction"])
    if not found["ok"]:
        return found
    if found["gap_mm"] > gap_tol_mm:
        return {"ok": False, "reason": "两条像光线没有交于一点", "gap_mm": found["gap_mm"]}
    point = np.asarray(found["object"], dtype=float)
    if point[1] <= 0.0:
        return {"ok": False, "reason": "交会点不在镜前", "gap_mm": found["gap_mm"]}
    if "film" in (kind_a, kind_b):
        normal, _, _, front, _ = film_basis(scene)
        camera = basis[0]
        if float(np.dot(camera - front, normal)) <= 0.0 or float(np.dot(point - front, normal)) <= 0.0:
            return {"ok": False, "reason": "物体或相机不在薄膜正面一侧", "gap_mm": found["gap_mm"]}
    return {"ok": True, "object": point.tolist(), "gap_mm": found["gap_mm"]}


def invert_observation(
    pixels: dict,
    scene: Scene,
    basis,
    z: float | None = None,
    gap_tol_mm: float = 1.0,
    *,
    pixel_coord: str = "continuous",
) -> dict:
    """Recover the point object from one frame of legal image pixels.

    - When all three image families (``direct``, ``bare``, ``film``) are given,
      every pair is inverted and all three pair results must succeed and agree
      within ``gap_tol_mm``.
    - When two families are given, their object rays are intersected.
    - When one family is given, it falls back to known height ``z``.
    """
    present = [key for key in ("direct", "bare", "film") if pixels.get(key) is not None]
    if len(present) == 3:
        pairs = [("direct", "bare"), ("direct", "film"), ("bare", "film")]
        pair_results = {}
        errors = []
        for kind_a, kind_b in pairs:
            name = f"{kind_a}+{kind_b}"
            found = invert_pair(
                pixels[kind_a], kind_a, pixels[kind_b], kind_b,
                scene, basis, gap_tol_mm, pixel_coord=pixel_coord,
            )
            pair_results[name] = found
            if not found["ok"]:
                errors.append(f"{name}: {found.get('reason', '反演失败')}")
        if errors:
            return {"ok": False, "reason": "；".join(errors), "pairs": pair_results}
        points = [np.asarray(pair_results[f"{a}+{b}"]["object"], dtype=float) for a, b in pairs]
        consistency = max(
            float(np.linalg.norm(points[0] - points[1])),
            float(np.linalg.norm(points[0] - points[2])),
            float(np.linalg.norm(points[1] - points[2])),
        )
        max_gap = max(float(res["gap_mm"]) for res in pair_results.values())
        if consistency > gap_tol_mm:
            return {
                "ok": False,
                "reason": f"三对双像反演结果不一致（最大偏差 {consistency:.3f} mm > 容差 {gap_tol_mm:g} mm）",
                "gap_mm": max_gap,
                "consistency_mm": consistency,
                "pairs": pair_results,
            }
        mean_point = (points[0] + points[1] + points[2]) / 3.0
        return {
            "ok": True,
            "object": mean_point.tolist(),
            "gap_mm": max_gap,
            "consistency_mm": consistency,
            "method": "direct+bare+film",
            "pairs": pair_results,
        }
    if len(present) == 2:
        kind_a, kind_b = present[0], present[1]
        found = invert_pair(
            pixels[kind_a], kind_a, pixels[kind_b], kind_b,
            scene, basis, gap_tol_mm, pixel_coord=pixel_coord,
        )
        if found["ok"]:
            found["method"] = f"{kind_a}+{kind_b}"
        return found
    if len(present) == 1:
        kind = present[0]
        solver = {"direct": invert_direct, "bare": invert_bare, "film": invert_film}[kind]
        found = solver(pixels[kind], scene, basis, z, pixel_coord=pixel_coord)
        if found["ok"]:
            found["method"] = kind
        return found
    return {"ok": False, "reason": "没有可用的像"}


def _is_aperture_clipped(kind: str, x_min: int, x_max: int, y_min: int, y_max: int, scene: Scene, basis) -> bool:
    if kind not in ("bare", "film"):
        return False
    camera = basis[0]
    if kind == "bare":
        plane_point = np.zeros(3)
        plane_normal = np.array([0.0, 1.0, 0.0])
        inside_fn = _inside_mirror
    else:
        plane_normal, _, _, plane_point, _ = film_basis(scene)
        inside_fn = _inside_film

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    probes = [
        (x_min - 1, cy),
        (x_max + 1, cy),
        (cx, y_min - 1),
        (cx, y_max + 1),
    ]
    for px, py in probes:
        if px < 0 or px >= scene.image_width or py < 0 or py >= scene.image_height:
            return True
        direction = pixel_direction((px, py), scene, basis, pixel_coord="index")
        t = _plane_hit(camera, direction, plane_point, plane_normal)
        if t is None or not inside_fn(camera + t * direction, scene):
            return True
    return False


def extract_rendered_pixels(
    render_result: dict,
    scene: Scene | None = None,
    *,
    threshold_ratio: float = 1e-4,
    prefer_front_channel: bool = True,
    wavelength_nm: float = 550.0,
) -> dict:
    """Extract point-model continuous pixel coordinates from rendered per-path images.

    How finite cube volume and back-face film reflections are handled:
    1. Each separated path image (``direct``, ``bare``, ``film``) has zero
       background. A low relative threshold (``threshold_ratio * peak``) retains
       both lit and ambient-shaded cube faces, avoiding Lambertian shading bias.
       The silhouette bounding-box centre in continuous coordinates
       ``((x_min + x_max + 1) / 2, (y_min + y_max + 1) / 2)`` tracks the cube
       centre projection to sub-pixel accuracy when unclipped.
    2. For the film image, if the renderer's front-face channel ``film_front``
       is present and ``prefer_front_channel=True``, its silhouette is used
       directly so the weaker back-face virtual image does not pull the centre.
       Otherwise, the combined ``film`` silhouette centre is shifted by
       ``-0.5 * delta_back`` using the slab thickness ``t`` and index ``n``.
    3. Probes 1 pixel outside each blob edge flag ``clipped_by_aperture`` when
       a finite cube blob is truncated by the mirror or film rectangle edge.
    """
    if scene is None:
        scene = Scene(**render_result["scene"])
    basis = _tracer_camera_basis(scene, look_at=scene.camera_look_at())
    images = render_result["images"]

    pixels = {}
    details = {}
    for key in ("direct", "bare", "film"):
        channel_name = key
        back_corrected = False
        if key == "film" and prefer_front_channel and "film_front" in images:
            channel_name = "film_front"
        intensity = np.asarray(images[channel_name], dtype=float).sum(axis=2)
        peak = float(intensity.max()) if intensity.size else 0.0
        if peak <= 0.0:
            pixels[key] = None
            details[key] = {"present": False, "source_channel": channel_name, "clipped_by_aperture": False}
            continue
        mask = intensity > peak * threshold_ratio
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            pixels[key] = None
            details[key] = {"present": False, "source_channel": channel_name, "clipped_by_aperture": False}
            continue
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        center = np.array([0.5 * (x_min + x_max + 1.0), 0.5 * (y_min + y_max + 1.0)], dtype=float)
        clipped = _is_aperture_clipped(key, x_min, x_max, y_min, y_max, scene, basis)

        back_shift_px = None
        if key == "film" and channel_name != "film_front":
            # Estimate local front-to-back pixel shift from an approximate object estimate.
            approx = invert_film(center, scene, basis)
            if approx["ok"]:
                obj = np.asarray(approx["object"], dtype=float)
                px_front = project_point(film_image(obj, scene), scene, basis)
                px_back = project_point(film_back_image(obj, scene, wavelength_nm), scene, basis)
                if px_front is not None and px_back is not None:
                    delta_back = px_back - px_front
                    center = center - 0.5 * delta_back
                    back_shift_px = delta_back.tolist()
                    back_corrected = True

        pixels[key] = center.tolist()
        details[key] = {
            "present": True,
            "source_channel": channel_name,
            "bbox": [x_min, y_min, x_max, y_max],
            "span_px": [x_max - x_min + 1, y_max - y_min + 1],
            "clipped_by_aperture": clipped,
            "back_face_corrected": back_corrected,
            "estimated_back_shift_px": back_shift_px,
        }

    return {
        "pixel": pixels,
        "details": details,
        "pixel_coord": "continuous",
        "look_at": scene.camera_look_at().tolist(),
        "model_note": "反演采用点物体与薄膜正面反射模型；已按分路全轮廓包围盒中心提取，并标出薄膜背面虚像分离/修正及孔径裁切状态。",
    }


def motion_forward(start, end, scene: Scene | None = None, look_at=None) -> dict:
    """Images of the point object at (a, b) and at (c, d), camera held fixed."""
    scene = default_scene() if scene is None else scene
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    resolved_look_at = _resolve_fixed_look_at(scene, look_at)
    basis = camera_basis(scene, resolved_look_at)
    first = predict_images(float(start[0]), float(start[1]), scene, basis)
    second = predict_images(float(end[0]), float(end[1]), scene, basis)
    delta_pixel = {}
    for key in ("direct", "bare", "film"):
        if first["pixel"][key] is None or second["pixel"][key] is None:
            delta_pixel[key] = None
        else:
            delta_pixel[key] = (np.asarray(second["pixel"][key]) - np.asarray(first["pixel"][key])).tolist()
    normal, _, _, _, _ = film_basis(scene)
    delta_object = np.array([end[0] - start[0], end[1] - start[1], 0.0])
    return {
        "start": first,
        "end": second,
        "delta_object_mm": delta_object.tolist(),
        "delta_virtual_mm": {
            "direct": delta_object.tolist(),
            "bare": np.array([delta_object[0], -delta_object[1], 0.0]).tolist(),
            "film": (householder(normal) @ delta_object).tolist(),
        },
        "delta_pixel": delta_pixel,
        "look_at": resolved_look_at.tolist(),
        "image_size": [int(scene.image_width), int(scene.image_height)],
        "pixel_coord": "continuous",
        "model": "point_object_front_film",
    }


def motion_inverse(
    start_pixels: dict,
    end_pixels: dict,
    scene: Scene | None = None,
    look_at=None,
    z: float | None = None,
    gap_tol_mm: float = 1.0,
    *,
    pixel_coord: str = "continuous",
) -> dict:
    """Recover point-object motion from two legal image frames under a fixed camera.

    Never reads ``scene.cube()`` for the camera aim point; uses ``look_at`` or
    the scene's fixed camera aim ``scene.fixed_look_at()``.
    """
    scene = default_scene() if scene is None else scene
    resolved_look_at = _resolve_fixed_look_at(scene, look_at)
    basis = camera_basis(scene, resolved_look_at)
    first = invert_observation(start_pixels, scene, basis, z, gap_tol_mm=gap_tol_mm, pixel_coord=pixel_coord)
    second = invert_observation(end_pixels, scene, basis, z, gap_tol_mm=gap_tol_mm, pixel_coord=pixel_coord)
    if not first["ok"] or not second["ok"]:
        return {
            "ok": False,
            "start": first,
            "end": second,
            "look_at": resolved_look_at.tolist(),
            "pixel_coord": pixel_coord,
            "reason": "像的变化不合法，不能唯一反推物体",
        }
    p0 = np.asarray(first["object"], dtype=float)
    p1 = np.asarray(second["object"], dtype=float)
    return {
        "ok": True,
        "start_object": p0.tolist(),
        "end_object": p1.tolist(),
        "delta_object_mm": (p1 - p0).tolist(),
        "start_xy": [float(p0[0]), float(p0[1])],
        "end_xy": [float(p1[0]), float(p1[1])],
        "method": [first.get("method"), second.get("method")],
        "start": first,
        "end": second,
        "look_at": resolved_look_at.tolist(),
        "pixel_coord": pixel_coord,
        "model": "point_object_front_film",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict image motion, or invert a legal image change.")
    parser.add_argument("--from", dest="start", nargs=2, type=float, metavar=("A", "B"), required=True)
    parser.add_argument("--to", dest="end", nargs=2, type=float, metavar=("C", "D"))
    parser.add_argument("--look-at", dest="look_at", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Fixed camera look-at point (defaults to the fixed camera of default_scene).")
    parser.add_argument("--invert", action="store_true", help="Treat the predicted pixels as observations and recover the motion.")
    args = parser.parse_args()
    scene = default_scene()
    look_at = args.look_at
    if args.end is None:
        basis = camera_basis(scene, look_at)
        print(json.dumps(predict_images(args.start[0], args.start[1], scene, basis), ensure_ascii=False, indent=2))
        return
    forward = motion_forward(args.start, args.end, scene, look_at=look_at)
    if not args.invert:
        print(json.dumps(forward, ensure_ascii=False, indent=2))
        return
    recovered = motion_inverse(
        forward["start"]["pixel"],
        forward["end"]["pixel"],
        scene,
        look_at=forward["look_at"],
    )
    print(json.dumps({"forward": forward, "inverse": recovered}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
