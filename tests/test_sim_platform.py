import unittest

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specsee.materials import aluminum_r, pmma_n
from specsee.tracer import Scene, aim_film, default_scene, render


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


if __name__ == "__main__":
    unittest.main()
