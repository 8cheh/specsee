"""Forward and inverse image motion for a fixed camera.

The object centre moves in the plane z = z0 from (a, b) to (c, d), where the
first coordinate is x and the second is the distance y from the mirror.
The camera pose stays fixed. A moving look-at point would drag the mirror
image back to the centre and hide the motion derived here.

Direct, bare-mirror, and front-face film images are stigmatic: each object
point has one virtual point. The transmit-return through a finite plate is
not used for the inverse, because a thick plate does not form one virtual
point independent of the camera ray.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from specsee.tracer import Scene, default_scene, film_basis, unit

EPS = 1e-9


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
    normal, _, _, front, _ = film_basis(scene)
    return reflect_point(point, front, normal)


def camera_basis(scene: Scene, look_at) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    camera = scene.camera()
    forward = unit(np.asarray(look_at, dtype=float) - camera)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return camera, forward, right, up


def project_point(point, scene: Scene, basis) -> np.ndarray | None:
    camera, forward, right, up = basis
    direction = np.asarray(point, dtype=float) - camera
    depth = float(np.dot(direction, forward))
    if depth <= EPS:
        return None
    half_h = np.tan(np.radians(scene.fov_deg) * 0.5)
    half_w = half_h * scene.image_width / scene.image_height
    x = float(np.dot(direction, right) / depth)
    y = float(np.dot(direction, up) / depth)
    col = (x / half_w * 0.5 + 0.5) * scene.image_width
    row = (0.5 - y / half_h * 0.5) * scene.image_height
    return np.array([col, row], dtype=float)


def pixel_direction(pixel, scene: Scene, basis) -> np.ndarray:
    _, forward, right, up = basis
    col, row = float(pixel[0]), float(pixel[1])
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


def predict_images(x: float, y: float, scene: Scene, basis) -> dict:
    point = object_point(x, y, scene)
    pixels = {}
    virtuals = image_points(point, scene)
    for key, virtual in virtuals.items():
        pixel = project_point(virtual, scene, basis)
        pixels[key] = None if pixel is None else pixel.tolist()
    return {"object": point.tolist(), "virtual": {k: v.tolist() for k, v in virtuals.items()}, "pixel": pixels}


def _plane_hit(origin, direction, plane_point, normal) -> float | None:
    denom = float(np.dot(direction, normal))
    if abs(denom) < EPS:
        return None
    t = float(np.dot(plane_point - origin, normal) / denom)
    if t <= EPS:
        return None
    return t


def _inside_mirror(hit, scene: Scene) -> bool:
    return abs(hit[0]) <= 0.5 * scene.mirror_width and 0.0 <= hit[2] <= scene.mirror_height


def _inside_film(hit, scene: Scene) -> bool:
    normal, axis_u, axis_v, front, _ = film_basis(scene)
    local = hit - front
    return abs(float(np.dot(local, axis_u))) <= 0.5 * scene.film_width and abs(float(np.dot(local, axis_v))) <= 0.5 * scene.film_height


def invert_direct(pixel, scene: Scene, basis, z: float | None = None) -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis)
    if abs(direction[2]) < EPS:
        return {"ok": False, "reason": "直视光线与高度平面平行"}
    t = (z - camera[2]) / direction[2]
    if t <= EPS:
        return {"ok": False, "reason": "直视交点不在相机前方"}
    point = camera + t * direction
    if point[1] <= 0.0:
        return {"ok": False, "reason": "直视交点不在镜前"}
    return {"ok": True, "object": point.tolist(), "ray_hit": point.tolist()}


def invert_bare(pixel, scene: Scene, basis, z: float | None = None) -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis)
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


def invert_film(pixel, scene: Scene, basis, z: float | None = None) -> dict:
    z = scene.cube_z if z is None else z
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis)
    normal, _, _, front, _ = film_basis(scene)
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
    if float(np.dot(point - front, normal)) * float(np.dot(camera - front, normal)) <= 0.0:
        return {"ok": False, "reason": "物体与相机不在薄膜同侧"}
    return {"ok": True, "object": point.tolist(), "virtual": virtual.tolist(), "hit": hit.tolist()}


def _reflect_direction(direction, normal) -> np.ndarray:
    normal = unit(np.asarray(normal, dtype=float))
    return unit(direction - 2.0 * np.dot(direction, normal) * normal)


def object_ray(pixel, kind: str, scene: Scene, basis) -> dict:
    """Ray, after the named reflection, on which the object must lie."""
    camera = basis[0]
    direction = pixel_direction(pixel, scene, basis)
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


def invert_pair(pixel_a, kind_a, pixel_b, kind_b, scene: Scene, basis, gap_tol_mm: float = 1.0) -> dict:
    ray_a = object_ray(pixel_a, kind_a, scene, basis)
    ray_b = object_ray(pixel_b, kind_b, scene, basis)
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
    return {"ok": True, "object": point.tolist(), "gap_mm": found["gap_mm"]}


def invert_observation(pixels: dict, scene: Scene, basis, z: float | None = None, gap_tol_mm: float = 1.0) -> dict:
    """Recover the object from one frame of legal image pixels.

    Prefer two image families, which fix the height. Fall back to one family
    and the known height z.
    """
    present = [key for key in ("direct", "bare", "film") if pixels.get(key) is not None]
    if len(present) >= 2:
        order = [("direct", "bare"), ("direct", "film"), ("bare", "film")]
        errors = []
        for kind_a, kind_b in order:
            if pixels.get(kind_a) is None or pixels.get(kind_b) is None:
                continue
            found = invert_pair(pixels[kind_a], kind_a, pixels[kind_b], kind_b, scene, basis, gap_tol_mm)
            if found["ok"]:
                found["method"] = f"{kind_a}+{kind_b}"
                return found
            errors.append(found.get("reason", "反演失败"))
        return {"ok": False, "reason": "；".join(errors) or "双像反演失败"}
    if len(present) == 1:
        kind = present[0]
        solver = {"direct": invert_direct, "bare": invert_bare, "film": invert_film}[kind]
        found = solver(pixels[kind], scene, basis, z)
        if found["ok"]:
            found["method"] = kind
        return found
    return {"ok": False, "reason": "没有可用的像"}


def motion_forward(start, end, scene: Scene | None = None, look_at=None) -> dict:
    """Images of the object at (a, b) and at (c, d), camera held fixed."""
    scene = default_scene() if scene is None else scene
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if look_at is None:
        look_at = mirror_image(object_point(start[0], start[1], scene))
    basis = camera_basis(scene, look_at)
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
        "look_at": np.asarray(look_at, dtype=float).tolist(),
    }


def motion_inverse(start_pixels: dict, end_pixels: dict, scene: Scene | None = None, look_at=None, z: float | None = None) -> dict:
    """Recover object motion from two legal image frames."""
    scene = default_scene() if scene is None else scene
    if look_at is None:
        look_at = mirror_image(scene.cube())
    basis = camera_basis(scene, look_at)
    first = invert_observation(start_pixels, scene, basis, z)
    second = invert_observation(end_pixels, scene, basis, z)
    if not first["ok"] or not second["ok"]:
        return {"ok": False, "start": first, "end": second, "reason": "像的变化不合法，不能唯一反推物体"}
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict image motion, or invert a legal image change.")
    parser.add_argument("--from", dest="start", nargs=2, type=float, metavar=("A", "B"), required=True)
    parser.add_argument("--to", dest="end", nargs=2, type=float, metavar=("C", "D"))
    parser.add_argument("--invert", action="store_true", help="Treat the predicted pixels as observations and recover the motion.")
    args = parser.parse_args()
    scene = default_scene()
    if args.end is None:
        basis = camera_basis(scene, mirror_image(object_point(args.start[0], args.start[1], scene)))
        print(json.dumps(predict_images(args.start[0], args.start[1], scene, basis), ensure_ascii=False, indent=2))
        return
    forward = motion_forward(args.start, args.end, scene)
    if not args.invert:
        print(json.dumps(forward, ensure_ascii=False, indent=2))
        return
    recovered = motion_inverse(forward["start"]["pixel"], forward["end"]["pixel"], scene, look_at=forward["look_at"])
    print(json.dumps({"forward": forward, "inverse": recovered}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
