import unittest
import warnings

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specsee.kernel import (
    EV_FILM_REFLECT,
    EV_FILM_TRANSMIT,
    EV_MIRROR,
    KIND_BARE,
    KIND_DIRECT,
    KIND_FILM,
    KIND_OTHER,
    KIND_THROUGH,
    classify_cube_path,
    trace_wavelength,
)
from specsee.materials import (
    aluminum_r,
    b3_range_status,
    b3_transmission_report,
    load_b3_transmission,
    pmma_n,
)
from specsee.server import (
    handle_kinematics_extract,
    handle_kinematics_forward,
    handle_kinematics_inverse,
    scene_from_payload,
)
from specsee.tracer import Scene, _scene_buffers, aim_film, default_scene, film_basis, render, unit


def _pack_events(*events: int) -> tuple[int, int]:
    seq = 0
    for ev in events:
        seq = (seq << 2) | ev
    return seq, len(events)


class TiltedFilmPlatformTest(unittest.TestCase):
    def test_material_curves_match_the_cited_visible_values(self):
        self.assertAlmostEqual(float(pmma_n(450.0)), 1.5006, delta=0.001)
        self.assertAlmostEqual(float(pmma_n(650.0)), 1.4881, delta=0.001)
        self.assertAlmostEqual(float(aluminum_r(550.0)), 0.915, delta=0.01)
        film_r = ((1.0 - float(pmma_n(550.0))) / (1.0 + float(pmma_n(550.0)))) ** 2
        self.assertAlmostEqual(film_r, 0.039, delta=0.002)

    def test_default_scene_separates_mirror_and_film_images(self):
        scene = default_scene()
        scene.image_width = 280
        scene.image_height = 196
        scene.wavelength_count = 8
        result = render(scene)
        self.assertGreater(result["energy"]["bare"], 10.0)
        self.assertGreater(result["energy"]["film"], 1.0)
        self.assertLess(result["energy"]["through"], 0.08 * result["energy"]["bare"])
        self.assertGreater(result["markers"]["separation_px"], 12.0)
        self.assertGreater(float(result["images"]["direct"].max()), float(result["images"]["bare"].max()))

    def test_turning_the_film_moves_the_film_image_only(self):
        first_scene = default_scene()
        first_scene.image_width = 280
        first_scene.image_height = 196
        first_scene.wavelength_count = 8
        first = render(first_scene)
        turned = default_scene()
        turned.image_width = 280
        turned.image_height = 196
        turned.wavelength_count = 8
        turned.film_x = -28.0
        aim_film(turned)
        second = render(turned)
        self.assertAlmostEqual(first["markers"]["mirror"][0], second["markers"]["mirror"][0], delta=1.0)
        self.assertAlmostEqual(first["markers"]["mirror"][1], second["markers"]["mirror"][1], delta=1.0)
        self.assertGreater(abs(first["markers"]["film"][0] - second["markers"]["film"][0]), 6.0)
        self.assertGreater(second["energy"]["film"], 1.0)

    def test_film_across_the_mirror_ray_makes_a_transmit_return(self):
        scene = aim_film(Scene(
            film_x=0.0, film_y=45.0, film_z=200.0,
            film_width=80.0, film_height=80.0,
            image_width=280, image_height=196, wavelength_count=8,
        ))
        result = render(scene)
        self.assertLess(result["energy"]["bare"], 1.0)
        self.assertGreater(result["energy"]["through"], 8.0)
        self.assertGreater(result["energy"]["film"], 1.0)
        self.assertLess(result["energy"]["through"], result["energy"]["direct"])

    def test_lamp_lights_the_cube_unevenly(self):
        scene = default_scene()
        scene.image_width = 280
        scene.image_height = 196
        scene.wavelength_count = 6
        image = render(scene)["images"]["direct"]
        lit = image[image.sum(axis=2) > 0.05]
        self.assertGreater(len(lit), 8)
        self.assertGreater(float(lit.max()), float(np.median(lit)) * 1.05)

    def test_path_classification_respects_interaction_sequence(self):
        self.assertEqual(classify_cube_path(*_pack_events()), KIND_DIRECT)
        self.assertEqual(classify_cube_path(*_pack_events(EV_MIRROR)), KIND_BARE)
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_REFLECT)), KIND_FILM)
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_TRANSMIT, EV_MIRROR)), KIND_THROUGH)
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_TRANSMIT, EV_MIRROR, EV_FILM_TRANSMIT)), KIND_THROUGH)
        self.assertEqual(classify_cube_path(*_pack_events(EV_MIRROR, EV_FILM_TRANSMIT)), KIND_THROUGH)
        # Film reflection followed by mirror must NOT be classified as KIND_THROUGH.
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_REFLECT, EV_MIRROR)), KIND_OTHER)
        self.assertEqual(classify_cube_path(*_pack_events(EV_MIRROR, EV_FILM_REFLECT)), KIND_OTHER)
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_REFLECT, EV_MIRROR, EV_FILM_TRANSMIT)), KIND_OTHER)
        self.assertEqual(classify_cube_path(*_pack_events(EV_FILM_TRANSMIT)), KIND_OTHER)

    def test_film_reflection_then_mirror_ray_is_not_classified_as_through(self):
        # Film yaw=60 deg (normal=(0.866, 0.5, 0)): a ray along -y reflects off
        # the film front face toward the mirror y=0, then reflects to the cube.
        scene = Scene(
            film_x=-60.0, film_y=40.0, film_z=125.0,
            film_yaw_deg=60.0, film_pitch_deg=0.0,
            film_width=60.0, film_height=60.0, film_thickness=1.0,
            cube_x=0.0, cube_y=120.0, cube_z=125.0, cube_size=20.0,
        )
        normal, _, _, front, _ = film_basis(scene)
        origin_pt = front + np.array([0.0, 120.0, 0.0])
        d_in = np.array([0.0, -1.0, 0.0])
        self.assertLess(float(np.dot(d_in, normal)), 0.0)
        d_ref = unit(d_in - 2.0 * np.dot(d_in, normal) * normal)
        self.assertLess(d_ref[1], -0.1)  # heads toward mirror y=0
        t_m = -front[1] / d_ref[1]
        m_hit = front + t_m * d_ref
        self.assertLess(abs(m_hit[0]), 0.5 * scene.mirror_width)
        d_after_m = np.array([d_ref[0], -d_ref[1], d_ref[2]])
        cube_pos = m_hit + 120.0 * d_after_m
        scene.cube_x, scene.cube_y, scene.cube_z = float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])

        geom, cube_box, mirror = _scene_buffers(scene)
        _, _, _, _, kinds, _, _, _, _ = trace_wavelength(
            origin_pt[None, :], d_in[None, :], geom, cube_box, mirror, scene.light(),
            1.5, 1.0, 6.7, 0.0, 8, 1e-6,
        )
        cube_kinds = [int(k) for k in kinds if k in (KIND_DIRECT, KIND_BARE, KIND_FILM, KIND_THROUGH, KIND_OTHER)]
        self.assertIn(KIND_OTHER, cube_kinds)
        self.assertNotIn(KIND_THROUGH, cube_kinds)

    def test_b3_reports_out_of_range_clipping_and_reliable_band(self):
        report = b3_transmission_report()
        self.assertEqual(report["out_of_range_count"], 12)
        self.assertEqual(report["above_100_count"], 12)
        self.assertAlmostEqual(report["max_percent"], 271.4, places=1)
        self.assertEqual(report["reliable_range_nm"], [400.0, 580.0])
        self.assertIn("[0%, 100%]", report["clip_rule"])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wl, tr = load_b3_transmission()
        self.assertTrue(any("12" in str(w.message) and "271.4" in str(w.message) for w in caught))
        self.assertTrue(np.all((tr >= 0.0) & (tr <= 1.0)))

        status_wide = b3_range_status(440.0, 680.0)
        self.assertTrue(status_wide["exceeds_reliable_range"])
        self.assertEqual(status_wide["unreliable_segments_nm"], [[580.0, 680.0]])

        status_safe = b3_range_status(440.0, 580.0)
        self.assertTrue(status_safe["within_reliable_range"])

        scene = default_scene()
        scene.film_preset = "b3"
        scene.image_width = 160
        scene.image_height = 120
        scene.wavelength_count = 4
        with warnings.catch_warnings(record=True) as caught_render:
            warnings.simplefilter("always")
            res = render(scene)
        self.assertIn("b3_data", res["material"])
        self.assertTrue(res["material"]["b3_data"]["exceeds_reliable_range"])
        self.assertTrue(any("400–580 nm" in str(w.message) for w in caught_render))

    def test_server_kinematics_endpoints_roundtrip_and_reject_invalid(self):
        fwd = handle_kinematics_forward({"start": [0, 180], "end": [30, 150]})
        self.assertIsNotNone(fwd["delta_pixel"]["direct"])
        self.assertIsNotNone(fwd["delta_pixel"]["bare"])
        self.assertIsNotNone(fwd["delta_pixel"]["film"])

        inv = handle_kinematics_inverse({
            "start_pixels": fwd["start"]["pixel"],
            "end_pixels": fwd["end"]["pixel"],
            "look_at": fwd["look_at"],
        })
        self.assertTrue(inv["ok"], inv)
        np.testing.assert_allclose(inv["start_xy"], [0.0, 180.0], atol=1e-6)
        np.testing.assert_allclose(inv["end_xy"], [30.0, 150.0], atol=1e-6)

        bad = handle_kinematics_inverse({
            "start_pixels": {
                "direct": fwd["start"]["pixel"]["direct"],
                "bare": fwd["start"]["pixel"]["bare"],
                "film": fwd["end"]["pixel"]["film"],
            },
            "end_pixels": fwd["end"]["pixel"],
            "look_at": fwd["look_at"],
        })
        self.assertFalse(bad["ok"])

        ext = handle_kinematics_extract({"image_width": 280, "image_height": 196, "wavelength_count": 4})
        self.assertIsNotNone(ext["pixel"]["direct"])
        self.assertIsNotNone(ext["pixel"]["bare"])
        self.assertIsNotNone(ext["pixel"]["film"])

        locked = scene_from_payload({"cube_x": 20.0, "cube_y": 160.0, "lock_look_at_mirror": True})
        self.assertEqual(locked.camera_mode, "fixed")
        np.testing.assert_allclose(locked.fixed_look_at(), [20.0, -160.0, locked.cube_z])

        # Method names and unknown keys are ignored; non-finite values are rejected.
        safe = scene_from_payload({"camera": "ignored", "unknown_field": 123})
        self.assertEqual(safe.camera_y, 600.0)
        with self.assertRaises(ValueError):
            scene_from_payload({"cube_x": float("nan")})
        with self.assertRaises(ValueError):
            scene_from_payload({"wavelength_start": 650.0, "wavelength_stop": 500.0})
        with self.assertRaises(ValueError):
            handle_kinematics_inverse({"start_pixels": {}, "end_pixels": {}, "z": float("nan")})

    def test_single_pixel_trace_does_not_truncate_film_hits(self):
        from specsee.materials import aluminum_nk
        from specsee.tracer import bulk_alpha_per_mm, camera_rays

        scene = aim_film(Scene(
            film_x=0.0, film_y=45.0, film_z=200.0,
            film_width=80.0, film_height=80.0,
            image_width=280, image_height=196, wavelength_count=8,
        ))
        res = render(scene)
        through_img = res["images"]["through"].sum(axis=2)
        row, col = np.unravel_index(np.argmax(through_img), through_img.shape)
        idx = int(row) * scene.image_width + int(col)
        origin, direction, *_ = camera_rays(scene)
        geom, cube_box, mirror = _scene_buffers(scene)
        n_f = float(pmma_n(550.0))
        al_n, al_k = aluminum_nk(550.0)
        alpha = bulk_alpha_per_mm(scene, 550.0, n_f)

        _, w1, _, _, k1, *_ = trace_wavelength(
            origin[idx:idx + 1], direction[idx:idx + 1], geom, cube_box, mirror, scene.light(),
            n_f, float(al_n), float(al_k), alpha, scene.max_depth, 1e-5,
        )
        batch_o = np.repeat(origin[idx:idx + 1], 20, axis=0)
        batch_d = np.repeat(direction[idx:idx + 1], 20, axis=0)
        batch_d[1:] = np.array([0.0, 0.0, 1.0])
        p2, w2, _, _, k2, *_ = trace_wavelength(
            batch_o, batch_d, geom, cube_box, mirror, scene.light(),
            n_f, float(al_n), float(al_k), alpha, scene.max_depth, 1e-5,
        )
        mask0 = p2 == 0
        self.assertGreater(len(k1), 6)
        self.assertEqual(k1.tolist(), k2[mask0].tolist())
        np.testing.assert_allclose(w1, w2[mask0])


if __name__ == "__main__":
    unittest.main()
