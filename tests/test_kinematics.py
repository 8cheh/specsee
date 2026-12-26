import unittest

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specsee.kinematics import (
    camera_basis,
    continuous_to_pixel_index,
    extract_rendered_pixels,
    film_image,
    invert_observation,
    mirror_image,
    motion_forward,
    motion_inverse,
    object_point,
    pixel_direction,
    pixel_index_to_continuous,
    predict_images,
    project_point,
)
from specsee.tracer import camera_rays, default_scene, render


class ImageMotionTest(unittest.TestCase):
    def setUp(self):
        self.scene = default_scene()
        self.scene.image_width = 560
        self.scene.image_height = 392

    def test_mirror_image_reverses_only_the_distance_from_the_mirror(self):
        point = object_point(12.0, 180.0, self.scene)
        image = mirror_image(point)
        np.testing.assert_allclose(image, [12.0, -180.0, self.scene.cube_z])

    def test_film_reflection_is_an_involution(self):
        point = object_point(-8.0, 170.0, self.scene)
        once = film_image(point, self.scene)
        twice = film_image(once, self.scene)
        np.testing.assert_allclose(twice, point, atol=1e-9)

    def test_forward_then_inverse_recovers_the_object_motion(self):
        start = (0.0, 180.0)
        end = (30.0, 150.0)
        forward = motion_forward(start, end, self.scene)
        recovered = motion_inverse(
            forward["start"]["pixel"],
            forward["end"]["pixel"],
            self.scene,
            look_at=forward["look_at"],
        )
        self.assertTrue(recovered["ok"], recovered)
        self.assertEqual(recovered["method"], ["direct+bare+film", "direct+bare+film"])
        np.testing.assert_allclose(recovered["start_xy"], start, atol=1e-6)
        np.testing.assert_allclose(recovered["end_xy"], end, atol=1e-6)

    def test_one_image_and_known_height_recovers_the_object(self):
        basis = camera_basis(self.scene, mirror_image(self.scene.cube()))
        predicted = predict_images(16.0, 165.0, self.scene, basis)
        for kind in ("direct", "bare", "film"):
            found = invert_observation({kind: predicted["pixel"][kind]}, self.scene, basis)
            self.assertTrue(found["ok"], (kind, found))
            np.testing.assert_allclose(found["object"][:2], [16.0, 165.0], atol=1e-6)

    def test_inconsistent_image_pair_is_rejected(self):
        basis = camera_basis(self.scene, mirror_image(self.scene.cube()))
        first = predict_images(0.0, 180.0, self.scene, basis)
        second = predict_images(40.0, 140.0, self.scene, basis)
        mixed = {"direct": first["pixel"]["direct"], "bare": second["pixel"]["bare"]}
        found = invert_observation(mixed, self.scene, basis)
        self.assertFalse(found["ok"])

    def test_moving_toward_the_mirror_reverses_the_virtual_mirror_shift(self):
        forward = motion_forward((0.0, 180.0), (0.0, 150.0), self.scene)
        np.testing.assert_allclose(forward["delta_virtual_mm"]["bare"], [0.0, 30.0, 0.0])
        np.testing.assert_allclose(forward["delta_virtual_mm"]["direct"], [0.0, -30.0, 0.0])

    def test_fixed_camera_stays_fixed_when_cube_moves(self):
        scene = default_scene()
        _, _, _, f0, _, _ = camera_rays(scene)
        scene.cube_x, scene.cube_y = 30.0, 150.0
        _, _, _, f1, _, _ = camera_rays(scene)
        self.assertAlmostEqual(float(np.linalg.norm(f1 - f0)), 0.0, places=12)

        # Opt-in follow_mirror mode re-aims at the cube's mirror image.
        scene.camera_mode = "follow_mirror"
        _, _, _, f_follow, _, _ = camera_rays(scene)
        self.assertGreater(float(np.linalg.norm(f_follow - f0)), 0.03)

    def test_predict_images_enforces_finite_mirror_and_film_aperture(self):
        basis = camera_basis(self.scene)
        # Repro from issue #2: cube at (80, 180) misses the film rectangle.
        predicted = predict_images(80.0, 180.0, self.scene, basis)
        self.assertIsNone(predicted["pixel"]["film"])
        self.assertFalse(predicted["visible"]["film"])
        self.assertIsNotNone(predicted["pixel"]["direct"])
        self.assertIsNotNone(predicted["pixel"]["bare"])

        # Far off-axis object misses the mirror aperture too.
        far = predict_images(350.0, 180.0, self.scene, basis)
        self.assertIsNone(far["pixel"]["bare"])
        self.assertFalse(far["visible"]["bare"])

    def test_three_images_must_all_agree_in_inversion(self):
        basis = camera_basis(self.scene)
        pos_a = predict_images(0.0, 180.0, self.scene, basis)
        pos_b = predict_images(30.0, 150.0, self.scene, basis)
        # Repro from issue #3: direct & bare from A, film from B.
        inconsistent = {
            "direct": pos_a["pixel"]["direct"],
            "bare": pos_a["pixel"]["bare"],
            "film": pos_b["pixel"]["film"],
        }
        found = invert_observation(inconsistent, self.scene, basis)
        self.assertFalse(found["ok"], found)

        # Consistent triple succeeds and reports all three families.
        consistent = pos_a["pixel"]
        ok = invert_observation(consistent, self.scene, basis)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["method"], "direct+bare+film")
        self.assertLess(ok["consistency_mm"], 1e-6)
        np.testing.assert_allclose(ok["object"][:2], [0.0, 180.0], atol=1e-6)

    def test_motion_inverse_ignores_scene_current_cube_position(self):
        start = (0.0, 180.0)
        end = (30.0, 150.0)
        forward = motion_forward(start, end, self.scene)
        # Move the cube in the scene; fixed camera look_at must stay unchanged.
        self.scene.cube_x, self.scene.cube_y = end
        recovered = motion_inverse(forward["start"]["pixel"], forward["end"]["pixel"], self.scene)
        self.assertTrue(recovered["ok"], recovered)
        np.testing.assert_allclose(recovered["start_xy"], start, atol=1e-6)
        np.testing.assert_allclose(recovered["end_xy"], end, atol=1e-6)

        # Non-fixed camera mode without explicit look_at is rejected.
        self.scene.camera_mode = "follow_mirror"
        with self.assertRaises(ValueError):
            motion_inverse(forward["start"]["pixel"], forward["end"]["pixel"], self.scene)

    def test_pixel_center_convention_matches_camera_rays(self):
        origin, directions, camera, forward, right, up = camera_rays(self.scene)
        basis = (camera, forward, right, up)
        for col, row in ((0, 0), (279, 195), (280, 196), (328, 203), (559, 391)):
            idx = row * self.scene.image_width + col
            raster_dir = directions[idx]
            dir_from_center = pixel_direction((col + 0.5, row + 0.5), self.scene, basis, pixel_coord="continuous")
            dir_from_index = pixel_direction((col, row), self.scene, basis, pixel_coord="index")
            np.testing.assert_allclose(dir_from_center, raster_dir, atol=1e-12)
            np.testing.assert_allclose(dir_from_index, raster_dir, atol=1e-12)
            projected = project_point(camera + 100.0 * raster_dir, self.scene, basis)
            np.testing.assert_allclose(projected, [col + 0.5, row + 0.5], atol=1e-10)
            np.testing.assert_array_equal(continuous_to_pixel_index(projected), [col, row])
            np.testing.assert_allclose(pixel_index_to_continuous([col, row]), [col + 0.5, row + 0.5])

    def test_extract_rendered_pixels_handles_volume_back_face_and_clipping(self):
        scene = default_scene()
        scene.film_thickness = 4.0
        scene.wavelength_count = 6
        rendered = render(scene)
        basis = camera_basis(scene)
        expected = predict_images(scene.cube_x, scene.cube_y, scene, basis)["pixel"]

        ext_front = extract_rendered_pixels(rendered, scene, prefer_front_channel=True)
        for key in ("direct", "bare", "film"):
            self.assertIsNotNone(ext_front["pixel"][key])
            err = float(np.linalg.norm(np.asarray(ext_front["pixel"][key]) - np.asarray(expected[key])))
            self.assertLess(err, 0.8, (key, ext_front["pixel"][key], expected[key]))
            self.assertFalse(ext_front["details"][key]["clipped_by_aperture"])

        # Combined-film fallback corrects back-face thickness offset.
        ext_combined = extract_rendered_pixels(rendered, scene, prefer_front_channel=False)
        self.assertTrue(ext_combined["details"]["film"]["back_face_corrected"])
        err_corr = float(np.linalg.norm(np.asarray(ext_combined["pixel"]["film"]) - np.asarray(expected["film"])))
        self.assertLess(err_corr, 0.9)

        # Invert extracted pixels back to cube centre.
        inv = invert_observation(ext_front["pixel"], scene, basis, gap_tol_mm=2.5)
        self.assertTrue(inv["ok"], inv)
        np.testing.assert_allclose(inv["object"][:2], [0.0, 180.0], atol=1.5)

        # Near film edge (30, 150), finite cube blob is partially clipped by film aperture.
        clipped_scene = default_scene()
        clipped_scene.cube_x, clipped_scene.cube_y = 30.0, 150.0
        clipped_scene.wavelength_count = 6
        clipped_render = render(clipped_scene)
        ext_clipped = extract_rendered_pixels(clipped_render, clipped_scene)
        self.assertTrue(ext_clipped["details"]["film"]["clipped_by_aperture"])

    def test_front_face_side_and_invalid_inputs_are_rejected(self):
        # Flip the film 180 deg around z so both camera and object sit on its back side.
        flipped = default_scene()
        flipped.film_yaw_deg = 180.0
        basis = camera_basis(flipped)
        pred = predict_images(0.0, 180.0, flipped, basis)
        self.assertIsNone(pred["pixel"]["film"])
        self.assertFalse(pred["visible"]["film"])

        # Non-finite pixels and degenerate camera look_at raise ValueError.
        with self.assertRaises(ValueError):
            pixel_direction((float("nan"), 100.0), self.scene, camera_basis(self.scene))
        with self.assertRaises(ValueError):
            camera_basis(self.scene, self.scene.camera())


if __name__ == "__main__":
    unittest.main()
