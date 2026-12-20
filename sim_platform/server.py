"""Local server for the mirror and tilted-film simulation platform.

Run from the project root:
    python sim_platform/server.py
Then open http://127.0.0.1:8891
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from sim_platform.tracer import Scene, aim_film, default_scene, probe_pixel, render, srgb_u8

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


def scene_from_payload(payload: dict) -> Scene:
    scene = default_scene()
    for key, value in payload.items():
        if hasattr(scene, key) and key != "film_preset":
            current = getattr(scene, key)
            setattr(scene, key, type(current)(value))
        elif key == "film_preset" and value in {"polymer", "b3", "clear"}:
            scene.film_preset = value
    scene.image_width = int(np.clip(scene.image_width, 160, 720))
    scene.image_height = int(np.clip(scene.image_height, 120, 520))
    scene.wavelength_count = int(np.clip(scene.wavelength_count, 4, 32))
    scene.film_thickness = float(np.clip(scene.film_thickness, 0.05, 8.0))
    scene.film_y = float(max(scene.film_y, 0.5 * scene.film_thickness + 1.0))
    if payload.get("preview"):
        scene.image_width = 280
        scene.image_height = 196
        scene.wavelength_count = 8
    if payload.get("aim_film"):
        aim_film(scene)
    return scene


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
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            scene = scene_from_payload(payload)
            if path == "/api/render":
                body = json.dumps(pack(scene)).encode("utf-8")
            elif path == "/api/probe":
                body = json.dumps(probe_pixel(scene, int(payload.get("col", 0)), int(payload.get("row", 0)))).encode("utf-8")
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
