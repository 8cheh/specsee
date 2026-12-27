"""Local server for the mirror and tilted-film simulation platform.

Run from the project root:
    python src/specsee/server.py
Then open http://127.0.0.1:8891
"""
from __future__ import annotations

from dataclasses import fields
import json
import struct
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from specsee.kinematics import (
    camera_basis,
    extract_rendered_pixels,
    motion_forward,
    motion_inverse,
    predict_images,
)
from specsee.tracer import Scene, aim_film, default_scene, probe_pixel, render, srgb_u8

HOST = "127.0.0.1"
PORT = 8891
STATIC = ROOT / "static" / "index.html"


def png_bytes(rgb: np.ndarray) -> bytes:
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def encode_image(linear: np.ndarray, stretch: bool) -> str:
    import base64

    if stretch:
        peak = float(linear.max())
        shown = linear / peak if peak > 0 else linear
    else:
        shown = linear
    return base64.b64encode(png_bytes(srgb_u8(shown))).decode("ascii")


SCENE_FIELD_NAMES = {f.name for f in fields(Scene)}


def scene_from_payload(payload: dict, *, allow_preview: bool = True) -> Scene:
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    scene = default_scene()
    for key, value in payload.items():
        if key == "film_preset":
            if value in {"polymer", "b3", "clear"}:
                scene.film_preset = value
        elif key == "camera_mode":
            if value in {"fixed", "follow_mirror"}:
                scene.camera_mode = value
        elif key in SCENE_FIELD_NAMES:
            current = getattr(scene, key)
            casted = type(current)(value)
            if isinstance(casted, float) and not np.isfinite(casted):
                raise ValueError(f"参数 {key} 必须是有限数值")
            setattr(scene, key, casted)
    scene.image_width = int(np.clip(scene.image_width, 160, 720))
    scene.image_height = int(np.clip(scene.image_height, 120, 520))
    scene.wavelength_count = int(np.clip(scene.wavelength_count, 4, 32))
    scene.fov_deg = float(np.clip(scene.fov_deg, 5.0, 120.0))
    scene.film_thickness = float(np.clip(scene.film_thickness, 0.05, 8.0))
    scene.film_y = float(max(scene.film_y, 0.5 * scene.film_thickness + 1.0))
    if scene.wavelength_stop < scene.wavelength_start:
        raise ValueError("wavelength_stop 不能小于 wavelength_start")
    if allow_preview and payload.get("preview"):
        scene.image_width = 280
        scene.image_height = 196
        scene.wavelength_count = 8
    if payload.get("aim_film"):
        aim_film(scene)
    if payload.get("lock_look_at_mirror"):
        scene.camera_mode = "fixed"
        scene.look_at_x = float(scene.cube_x)
        scene.look_at_y = float(-scene.cube_y)
        scene.look_at_z = float(scene.cube_z)
    return scene


def _parse_xy(raw, name: str) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name} 必须是长度为 2 的 [x, y] 坐标")
    vals = [float(raw[0]), float(raw[1])]
    if not all(np.isfinite(vals)):
        raise ValueError(f"{name} 必须是有限数值")
    return vals


def _parse_pixel_frame(raw, name: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} 必须是包含 direct/bare/film 的字典")
    frame = {}
    for key in ("direct", "bare", "film"):
        val = raw.get(key)
        if val is None:
            frame[key] = None
            continue
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(f"{name}.{key} 必须是 [u, v] 或 null")
        pair = [float(val[0]), float(val[1])]
        if not all(np.isfinite(pair)):
            raise ValueError(f"{name}.{key} 必须是有限数值")
        frame[key] = pair
    return frame


def _parse_look_at(payload: dict, scene: Scene) -> list[float]:
    raw = payload.get("look_at")
    if raw is None:
        return scene.fixed_look_at().tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError("look_at 必须是长度为 3 的 [x, y, z] 坐标")
    vals = [float(v) for v in raw]
    if not all(np.isfinite(vals)):
        raise ValueError("look_at 必须是有限数值")
    return vals


def pack(scene: Scene) -> dict:
    result = render(scene)
    images = result["images"]
    return {
        "scene": result["scene"],
        "energy": result["energy"],
        "markers": result["markers"],
        "layout": result["layout"],
        "rays": result["rays"],
        "material": result["material"],
        "wavelength_nm": result["wavelength_nm"],
        "spectrum": result["spectrum"],
        "render_ms": result["render_ms"],
        "images": {
            "composite": encode_image(images["composite"], stretch=False),
            "bare": encode_image(images["bare"], stretch=True),
            "film": encode_image(images["film"], stretch=True),
            "through": encode_image(images["through"], stretch=True),
            "direct": encode_image(images["direct"], stretch=True),
        },
    }


def handle_kinematics_forward(payload: dict) -> dict:
    scene = scene_from_payload(payload, allow_preview=False)
    start = _parse_xy(payload.get("start", [scene.cube_x, scene.cube_y]), "start")
    end = _parse_xy(payload.get("end", [scene.cube_x + 30.0, max(scene.cube_y - 30.0, 20.0)]), "end")
    look_at = _parse_look_at(payload, scene)
    return motion_forward(start, end, scene, look_at=look_at)


def handle_kinematics_inverse(payload: dict) -> dict:
    scene = scene_from_payload(payload, allow_preview=False)
    start_pixels = _parse_pixel_frame(payload.get("start_pixels", {}), "start_pixels")
    end_pixels = _parse_pixel_frame(payload.get("end_pixels", {}), "end_pixels")
    look_at = _parse_look_at(payload, scene)
    z = payload.get("z")
    z_val = None if z is None or z == "" else float(z)
    if z_val is not None and not np.isfinite(z_val):
        raise ValueError("z 必须是有限数值")
    gap_tol_mm = float(payload.get("gap_tol_mm", 1.0))
    if not np.isfinite(gap_tol_mm) or gap_tol_mm <= 0.0:
        raise ValueError("gap_tol_mm 必须是正数")
    pixel_coord = str(payload.get("pixel_coord", "continuous"))
    return motion_inverse(
        start_pixels,
        end_pixels,
        scene,
        look_at=look_at,
        z=z_val,
        gap_tol_mm=gap_tol_mm,
        pixel_coord=pixel_coord,
    )


def handle_kinematics_extract(payload: dict) -> dict:
    scene = scene_from_payload(payload, allow_preview=False)
    scene.camera_mode = "fixed"
    if payload.get("look_at") is not None:
        lx, ly, lz = _parse_look_at(payload, scene)
        scene.look_at_x, scene.look_at_y, scene.look_at_z = lx, ly, lz
    rendered = render(scene)
    extracted = extract_rendered_pixels(rendered, scene)
    basis = camera_basis(scene, scene.fixed_look_at())
    predicted = predict_images(scene.cube_x, scene.cube_y, scene, basis)
    extracted["predicted_point"] = predicted
    return extracted


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stdout.write("%s - %s\n" % (self.address_string(), format % args))

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/default":
            scene = default_scene()
            self._send(200, json.dumps(pack(scene)).encode("utf-8"), "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/render":
                scene = scene_from_payload(payload)
                body = json.dumps(pack(scene)).encode("utf-8")
            elif path == "/api/probe":
                scene = scene_from_payload(payload, allow_preview=False)
                body = json.dumps(probe_pixel(scene, int(payload.get("col", 0)), int(payload.get("row", 0)))).encode("utf-8")
            elif path == "/api/kinematics/forward":
                body = json.dumps(handle_kinematics_forward(payload)).encode("utf-8")
            elif path == "/api/kinematics/inverse":
                body = json.dumps(handle_kinematics_inverse(payload)).encode("utf-8")
            elif path == "/api/kinematics/extract":
                body = json.dumps(handle_kinematics_extract(payload)).encode("utf-8")
            else:
                self._send(404, b"not found", "text/plain")
                return
        except Exception as exc:  # the page shows the message
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json")
            return
        self._send(200, body, "application/json")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"仿真平台 http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
