import unittest

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specsee.kinematics import (
    film_image,
    invert_observation,
    mirror_image,
    motion_forward,
    motion_inverse,
    object_point,
    predict_images,
    camera_basis,
)
from specsee.tracer import default_scene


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


if __name__ == "__main__":
    unittest.main()
