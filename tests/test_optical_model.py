import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))

try:
    from optical_model import (Setup, aggregate_aperture_spectra, aperture_camera_points, camera_imaging_summary,
                               camera_look_at_point, compose_camera_images, dispersion_coverage_summary, load_setup,
                               mirror_facing_center, mirror_intersection,
                               project_virtual_image_to_sensor, object_patch_region_fractions, plot_energy_budget, plot_spectrum, rgb_response, sample_motion_path,
                               spectral_wavelength_grid, tmm_spectrum, trace_aperture_bundle,
                               trace_object_patch, summarize_object_patch)
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        f"legacy optional dependency missing ({exc.name}); install with: pip install -e \".[legacy]\""
    ) from exc


class GeometryTests(unittest.TestCase):
    def test_motion_path_sample_count_and_endpoints(self):
        setup = Setup(motion_start_xyz_mm=[-10, 100, 20], motion_end_xyz_mm=[30, 200, 80],
                      motion_path_samples=17)
        points = sample_motion_path(setup)
        self.assertEqual(points.shape, (17, 3))
        np.testing.assert_allclose(points[0], [-10, 100, 20])
        np.testing.assert_allclose(points[-1], [30, 200, 80])
        with self.assertRaisesRegex(ValueError, "integer >= 2"):
            Setup(motion_path_samples=1).validate()
        with self.assertRaisesRegex(ValueError, "integer >= 2"):
            Setup(motion_path_samples=2.5).validate()

    def test_spectral_grid_includes_endpoints_and_handles_nondividing_step(self):
        grid = spectral_wavelength_grid(Setup(wavelength_start_nm=410, wavelength_end_nm=500,
                                              wavelength_step_nm=30))
        np.testing.assert_allclose(grid, [410, 440, 470, 500])
        one_step = spectral_wavelength_grid(Setup(wavelength_start_nm=410, wavelength_end_nm=420,
                                                  wavelength_step_nm=30))
        np.testing.assert_allclose(one_step, [410, 420])
        with self.assertRaisesRegex(ValueError, "wavelength range"):
            Setup(wavelength_start_nm=500, wavelength_end_nm=400).validate()
        with self.assertRaisesRegex(ValueError, "wavelength_step_nm must be positive"):
            Setup(wavelength_step_nm=0).validate()

    def test_spectrum_plot_labels_actual_xyz_position(self):
        rows = [{
            "wavelength_nm": wl,
            "reflectance_observed_pupil_weighted": 0.5,
            "reflectance_film_unpolarized": 0.6,
            "reflectance_bare_mirror_unpolarized": 0.4,
            "reflectance_change_film_minus_bare": 0.2,
        } for wl in (450, 550, 650)]
        rays = [{"object_xyz_mm": [12, 240, 95], "incidence_deg": 31.5}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "spectrum.svg"
            plot_spectrum({0: rows}, rays, path)
            svg = path.read_text(encoding="utf-8")
        self.assertIn("(12, 240, 95) mm", svg)
        self.assertIn("31.5", svg)
        self.assertNotIn("object x=0", svg)

    def test_empty_spectrum_and_energy_plots_write_placeholders(self):
        with tempfile.TemporaryDirectory() as temp:
            spectrum_path = Path(temp) / "spectrum.svg"
            energy_path = Path(temp) / "energy.svg"
            plot_spectrum({}, [], spectrum_path)
            plot_energy_budget(Setup(), [], {}, energy_path)
            spectrum_svg = spectrum_path.read_text(encoding="utf-8")
            energy_svg = energy_path.read_text(encoding="utf-8")
        self.assertIn("No visible mirror reflection", spectrum_svg)
        self.assertIn("spectrum not computed", spectrum_svg)
        self.assertIn("No visible mirror reflection", energy_svg)
        self.assertIn("energy spectrum not computed", energy_svg)

    def test_reflection_law_and_horizontal_path(self):
        setup = Setup()
        for x in np.linspace(-130, 130, 9):
            ray = mirror_intersection(setup, object_x_mm=float(x))
            self.assertAlmostEqual(ray["reflection_law_alignment"], 1.0, places=12)
            self.assertTrue(ray["within_mirror"])

    def test_zero_aperture_is_pinhole(self):
        setup = Setup(camera_aperture_diameter_mm=0)
        self.assertEqual(len(aperture_camera_points(setup)), 1)
        bundle = trace_aperture_bundle(setup, [0, 200, 80])
        self.assertEqual(len(bundle), 1)
        self.assertEqual(bundle[0]["region"], "film")

    def test_aperture_crossing_mirror_plane_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cross or touch the mirror plane"):
            aperture_camera_points(Setup(camera_y_mm=10, camera_aperture_diameter_mm=30))

    def test_aperture_disk_edge_crossing_is_caught_without_sample_crossing(self):
        setup = Setup(camera_y_mm=10, camera_aperture_diameter_mm=20.1,
                      camera_aperture_samples=4)
        center = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm])
        target = camera_look_at_point(setup)
        axis = (target - center) / np.linalg.norm(target - center)
        helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        basis_x = np.cross(axis, helper)
        basis_x /= np.linalg.norm(basis_x)
        basis_y = np.cross(axis, basis_x)
        sampled_radial_y = [
            center[1] + (setup.camera_aperture_diameter_mm / 2) * np.sqrt((i + 0.5) / 4)
            * (np.cos(i * np.pi * (3 - np.sqrt(5))) * basis_x[1]
               + np.sin(i * np.pi * (3 - np.sqrt(5))) * basis_y[1])
            for i in range(4)
        ]
        self.assertGreater(min(sampled_radial_y), 0)
        with self.assertRaisesRegex(ValueError, "cross or touch the mirror plane"):
            aperture_camera_points(setup)

    def test_equal_area_pupil_samples_are_deterministic_and_interior(self):
        setup = Setup(camera_aperture_diameter_mm=40, camera_aperture_samples=64)
        first = aperture_camera_points(setup)
        second = aperture_camera_points(setup)
        self.assertEqual(first, second)
        center = np.array([setup.camera_x_mm, setup.camera_y_mm, setup.camera_height_mm])
        distances = [np.linalg.norm(np.asarray(point) - center) for point in first]
        self.assertEqual(len(first), 64)
        self.assertGreater(min(distances), 0)
        self.assertLess(max(distances), setup.camera_aperture_diameter_mm / 2)
        self.assertTrue(np.all(np.asarray(first)[:, 1] > 0))

    def test_finite_aperture_can_straddle_film_boundary(self):
        setup = Setup(camera_aperture_diameter_mm=40, camera_aperture_samples=64)
        bundle = trace_aperture_bundle(setup, [0, 200, 110])
        regions = [ray["region"] for ray in bundle]
        self.assertEqual(len(bundle), setup.camera_aperture_samples)
        self.assertIn("film", regions)
        self.assertIn("bare_mirror", regions)
        self.assertTrue(all(abs(ray["reflection_law_alignment"] - 1) < 1e-12 for ray in bundle))

    def test_aperture_spectrum_uses_hit_region_and_miss_weight(self):
        film = [{"wavelength_nm": 500, "reflectance_film_unpolarized": 0.8,
                 "reflectance_bare_mirror_unpolarized": 0.9}]
        bare = [{"wavelength_nm": 500, "reflectance_film_unpolarized": 0.7,
                 "reflectance_bare_mirror_unpolarized": 0.6}]
        rows = aggregate_aperture_spectra([("film", film), ("bare_mirror", bare)], 4)
        self.assertAlmostEqual(rows[0]["reflectance_observed_over_visible_pupil"], 0.7)
        self.assertAlmostEqual(rows[0]["reflectance_observed_pupil_weighted"], 0.35)
        self.assertAlmostEqual(rows[0]["pupil_visible_fraction"], 0.5)

    def test_optional_camera_sensor_projection(self):
        pinhole = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                        camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                        camera_resolution_y_px=1080)
        projected = project_virtual_image_to_sensor(pinhole, [0, 200, 80])
        self.assertTrue(projected["in_front_of_camera"])
        self.assertTrue(projected["in_frame"])
        self.assertGreaterEqual(projected["pixel_x"], 0)
        self.assertLessEqual(projected["pixel_x"], 1920)
        shifted = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                        camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                        camera_resolution_y_px=1080, camera_principal_point_x_px=1000.0,
                        camera_principal_point_y_px=500.0)
        distorted = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                          camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                          camera_resolution_y_px=1080, camera_distortion_k1=0.08)
        object_off_axis = [400, 200, 80]
        undistorted_projection = project_virtual_image_to_sensor(pinhole, object_off_axis)
        zero_coeff_projection = project_virtual_image_to_sensor(
            Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                  camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                  camera_resolution_y_px=1080, camera_distortion_k1=0.0), object_off_axis
        )
        self.assertEqual(undistorted_projection, zero_coeff_projection)
        distorted_projection = project_virtual_image_to_sensor(distorted, object_off_axis)
        self.assertNotAlmostEqual(distorted_projection["pixel_x"], undistorted_projection["pixel_x"])
        tangential = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                           camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                           camera_resolution_y_px=1080, camera_distortion_p1=0.01,
                           camera_distortion_p2=-0.005)
        tangential_projection = project_virtual_image_to_sensor(tangential, object_off_axis)
        x_norm = undistorted_projection["sensor_x_mm"] / tangential.camera_focal_length_mm
        y_norm = -undistorted_projection["sensor_y_mm"] / tangential.camera_focal_length_mm
        radius2 = x_norm ** 2 + y_norm ** 2
        p1, p2 = tangential.camera_distortion_p1, tangential.camera_distortion_p2
        expected_y_down = (y_norm * (1 + tangential.camera_distortion_k1 * radius2)
                           + p1 * (radius2 + 2 * y_norm ** 2) + 2 * p2 * x_norm * y_norm)
        expected_pixel_y = 540 + tangential.camera_focal_length_mm * expected_y_down / 24 * 1080
        self.assertAlmostEqual(tangential_projection["pixel_y"], expected_pixel_y)
        self.assertNotAlmostEqual(tangential_projection["pixel_y"], undistorted_projection["pixel_y"])
        summary = camera_imaging_summary(distorted, [])
        self.assertEqual(summary["distortion_model"],
                         "Brown-Conrady normalized sensor coordinates (x right, y down)")
        self.assertEqual(summary["distortion_coefficients"]["k1"], 0.08)
        with self.assertRaisesRegex(ValueError, "nonzero camera distortion requires"):
            Setup(camera_distortion_k1=0.1).validate()
        with self.assertRaisesRegex(ValueError, "finite"):
            Setup(camera_distortion_k2=math.nan).validate()

        shifted_summary = camera_imaging_summary(shifted, [])
        self.assertEqual(shifted_summary["principal_point_px"], [1000.0, 500.0])
        self.assertNotAlmostEqual(shifted_summary["left_fov_deg"], shifted_summary["right_fov_deg"])
        self.assertNotAlmostEqual(shifted_summary["top_fov_deg"], shifted_summary["bottom_fov_deg"])
        self.assertAlmostEqual(shifted_summary["horizontal_fov_deg"],
                               shifted_summary["left_fov_deg"] + shifted_summary["right_fov_deg"])
        self.assertEqual(camera_imaging_summary(pinhole, [])["principal_point_px"], [960.0, 540.0])
        near_edge_object = [400, 200, 80]
        edge_camera = Setup(camera_x_mm=-180.0, camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                            camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                            camera_resolution_y_px=1080)
        base_edge_projection = project_virtual_image_to_sensor(edge_camera, near_edge_object)
        shifted_right = Setup(camera_x_mm=-180.0, camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                              camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                              camera_resolution_y_px=1080, camera_principal_point_x_px=1500.0,
                              camera_principal_point_y_px=540.0)
        shifted_edge_projection = project_virtual_image_to_sensor(shifted_right, near_edge_object)
        self.assertTrue(base_edge_projection["in_frame"])
        self.assertLessEqual(abs(shifted_edge_projection["sensor_x_mm"]), 18.0)
        self.assertGreater(shifted_edge_projection["pixel_x"], 1920)
        self.assertFalse(shifted_edge_projection["in_frame"])
        with self.assertRaisesRegex(ValueError, "principal point x must lie within sensor resolution"):
            Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                  camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                  camera_resolution_y_px=1080, camera_principal_point_x_px=2500,
                  camera_principal_point_y_px=540).validate()
        with self.assertRaisesRegex(ValueError, "principal point x and y"):
            Setup(camera_principal_point_x_px=960).validate()
        with self.assertRaisesRegex(ValueError, "requires complete camera imaging"):
            Setup(camera_principal_point_x_px=960, camera_principal_point_y_px=540).validate()
        with self.assertRaisesRegex(ValueError, "finite"):
            Setup(camera_focal_length_mm=50, camera_sensor_width_mm=36,
                  camera_sensor_height_mm=24, camera_resolution_x_px=1920,
                  camera_resolution_y_px=1080, camera_principal_point_x_px=math.nan,
                  camera_principal_point_y_px=540).validate()
        with self.assertRaisesRegex(ValueError, "finite"):
            project_virtual_image_to_sensor(pinhole, [0, math.nan, 80])
        outside = project_virtual_image_to_sensor(pinhole, [2000, 200, 80])
        self.assertFalse(outside["in_frame"])
        self.assertIsNone(project_virtual_image_to_sensor(Setup(), [0, 200, 80]))

    def test_camera_look_at_changes_projection_and_is_validated(self):
        base = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                     camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                     camera_resolution_y_px=1080)
        offset = Setup(camera_focal_length_mm=50.0, camera_sensor_width_mm=36.0,
                       camera_sensor_height_mm=24.0, camera_resolution_x_px=1920,
                       camera_resolution_y_px=1080, camera_look_at_xyz_mm=[50, 0, 220])
        base_pixel = project_virtual_image_to_sensor(base, [0, 200, 80])["pixel_x"]
        offset_pixel = project_virtual_image_to_sensor(offset, [0, 200, 80])["pixel_x"]
        self.assertNotAlmostEqual(base_pixel, offset_pixel, places=3)
        summary = camera_imaging_summary(offset, [])
        self.assertEqual(summary["look_at_xyz_mm"], [50.0, 0.0, 220.0])
        self.assertIn("look_at_xyz_mm", summary["projection"])
        self.assertNotIn("mirror center", summary["projection"])
        with self.assertRaisesRegex(ValueError, "within its bounds"):
            Setup(camera_look_at_xyz_mm=[500, 0, 200]).validate()

        with self.assertRaisesRegex(ValueError, "supplied together"):
            Setup(camera_focal_length_mm=50.0).validate()

    def test_rectangular_object_surface_spans_mirror_regions(self):
        setup = Setup(object_width_mm=100, object_height_extent_mm=120,
                      object_surface_samples_x=5, object_surface_samples_z=7)
        samples = trace_object_patch(setup, [0, 200, 80])
        summary = summarize_object_patch(samples)
        self.assertEqual(summary["sample_count"], 35)
        self.assertGreater(summary["region_fractions"]["film"], 0)
        self.assertGreater(summary["region_fractions"]["bare_mirror"], 0)
        self.assertAlmostEqual(sum(summary["region_fractions"].values()), 1.0)

    def test_object_patch_uses_equal_area_cell_centers(self):
        setup = Setup(object_width_mm=100, object_height_extent_mm=60,
                      object_surface_samples_x=4, object_surface_samples_z=3)
        samples = trace_object_patch(setup, [0, 200, 80])
        xs = sorted({sample["object_xyz_mm"][0] for sample in samples})
        zs = sorted({sample["object_xyz_mm"][2] for sample in samples})
        self.assertEqual(xs, [-37.5, -12.5, 12.5, 37.5])
        self.assertEqual(zs, [60.0, 80.0, 100.0])

    def test_object_patch_region_fractions_are_analytic_and_grid_independent(self):
        setup = Setup(object_width_mm=100, object_height_extent_mm=120)
        center = [0, 200, 80]
        exact = object_patch_region_fractions(setup, center)
        self.assertAlmostEqual(exact["film"], 72.5 / 90.0)
        self.assertAlmostEqual(exact["bare_mirror"], 17.5 / 90.0)
        self.assertAlmostEqual(exact["miss"], 0.0)
        self.assertAlmostEqual(sum(exact.values()), 1.0)

        coarse = summarize_object_patch(trace_object_patch(setup, center), exact)
        setup.object_surface_samples_x = 13
        setup.object_surface_samples_z = 17
        fine = summarize_object_patch(trace_object_patch(setup, center), exact)
        self.assertEqual(coarse["region_fractions"], fine["region_fractions"])
        camera_points = np.asarray(aperture_camera_points(
            Setup(camera_aperture_diameter_mm=30, camera_aperture_samples=16)
        ))
        aperture_fractions = object_patch_region_fractions(setup, center, camera_points)
        self.assertAlmostEqual(sum(aperture_fractions.values()), 1.0)
        with self.assertRaisesRegex(ValueError, "at least one camera position"):
            object_patch_region_fractions(setup, center, [])

    def test_object_patch_boundary_point_belongs_to_one_mirror_region(self):
        setup = Setup(object_width_mm=0, object_height_extent_mm=0)
        object_z_at_boundary = 450.0 + (setup.film_boundary_height_mm - 450.0) / 0.75
        fractions = object_patch_region_fractions(setup, [0, 200, object_z_at_boundary])
        self.assertEqual(fractions["film"], 1.0)
        self.assertEqual(fractions["bare_mirror"], 0.0)
        self.assertEqual(fractions["miss"], 0.0)
        self.assertAlmostEqual(sum(fractions.values()), 1.0)

    def test_object_patch_reports_sensor_frame_fraction(self):
        setup = Setup(object_width_mm=20, object_height_extent_mm=20,
                      camera_focal_length_mm=50, camera_sensor_width_mm=36,
                      camera_sensor_height_mm=24, camera_resolution_x_px=1920,
                      camera_resolution_y_px=1080)
        summary = summarize_object_patch(trace_object_patch(setup, [0, 200, 80]))
        self.assertTrue(summary["sensor_projection_enabled"])
        self.assertGreaterEqual(summary["sensor_in_frame_fraction"], 0)
        self.assertLessEqual(summary["sensor_in_frame_fraction"], 1)

        disabled = summarize_object_patch(trace_object_patch(Setup(), [0, 200, 80]))
        self.assertFalse(disabled["sensor_projection_enabled"])
        self.assertIsNone(disabled["sensor_in_frame_fraction"])

        setup = Setup()
        film_ray = mirror_intersection(setup, object_position_mm=[0, 200, 80])
        bare_ray = mirror_intersection(setup, object_position_mm=[0, 200, 300])
        self.assertEqual(film_ray["region"], "film")
        self.assertEqual(bare_ray["region"], "bare_mirror")
        self.assertAlmostEqual(film_ray["reflection_law_alignment"], 1.0, places=12)

    def test_miss_is_reported(self):
        ray = mirror_intersection(Setup(), object_position_mm=[2000, 200, 80])
        self.assertEqual(ray["region"], "miss")
        self.assertFalse(ray["within_mirror"])

    def test_rejects_nonfinite_object_positions(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            mirror_intersection(Setup(), object_position_mm=[math.nan, 200, 80])
        with self.assertRaisesRegex(ValueError, "finite"):
            mirror_intersection(Setup(), object_x_mm=math.inf)


class MaterialValidationTests(unittest.TestCase):
    def test_object_reflectance_is_bounded_but_illuminant_spd_is_relative(self):
        curves = [[400, 0.5], [700, 0.8]]
        rgb_inputs = {
            "illuminant_spd": [[400, 10.0], [700, 25.0]],
            "object_reflectance": curves,
            "camera_sensitivity": {channel: curves for channel in ("R", "G", "B")},
        }
        Setup(rgb_inputs=rgb_inputs).validate()
        invalid = {**rgb_inputs, "object_reflectance": [[400, 0.5], [700, 1.01]]}
        with self.assertRaisesRegex(ValueError, "object_reflectance values fall outside"):
            Setup(rgb_inputs=invalid).validate()

    def test_rejects_nonfinite_substrate_dispersion(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            Setup(substrate_dispersion=[[380, 0.2, 3.0], [550, math.nan, 4.0]]).validate()

    def test_rejects_nonmonotonic_film_dispersion(self):
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            Setup(film_layers=[{"thickness_nm": 50, "dispersion": [[550, 2.0, 0], [450, 2.1, 0]]}]).validate()

    def test_rejects_nonfinite_geometry(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            Setup(camera_height_mm=math.inf).validate()

    def test_rejects_nonfinite_motion_path(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            Setup(motion_start_xyz_mm=[math.nan, 200, 80],
                  motion_end_xyz_mm=[130, 200, 80]).validate()

    def test_loads_legacy_single_layer_config(self):
        old_config = {
            "mirror_width_mm": 300,
            "mirror_height_mm": 400,
            "camera_x_mm": -180,
            "camera_y_mm": 600,
            "camera_height_mm": 450,
            "object_x_mm": 0,
            "object_y_mm": 200,
            "object_height_mm": 80,
            "object_motion_min_x_mm": -130,
            "object_motion_max_x_mm": 130,
            "film_boundary_height_mm": 200,
            "film_n": 1.7,
            "film_thickness_nm": 85,
            "ambient_n": 1,
            "substrate_n_real": 0.15,
            "substrate_n_imag": 4,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.json"
            import json
            path.write_text(json.dumps(old_config), encoding="utf-8")
            setup = load_setup(path)
            self.assertAlmostEqual(setup.film_layers[0]["n_real"], 1.7)
            migrated = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(migrated["motion_start_xyz_mm"], [-130, 200, 80])
            self.assertEqual(migrated["motion_path_samples"], 9)
            self.assertEqual(migrated["wavelength_start_nm"], 380.0)
            self.assertEqual(migrated["wavelength_end_nm"], 780.0)
            self.assertEqual(migrated["wavelength_step_nm"], 5.0)
            self.assertIsNone(migrated["camera_principal_point_x_px"])
            self.assertIsNone(migrated["camera_principal_point_y_px"])
            self.assertEqual(migrated["camera_distortion_k1"], 0.0)
            self.assertEqual(migrated["camera_distortion_p2"], 0.0)
            self.assertIn("substrate_dispersion", migrated)

    def test_loads_utf8_bom_config(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bom.json"
            path.write_text("\ufeff" + json.dumps({}), encoding="utf-8")
            setup = load_setup(path)
        self.assertEqual(setup.mirror_width_mm, 300.0)
        self.assertIsNone(setup.camera_focal_length_mm)


class ThinFilmTests(unittest.TestCase):
    def test_dispersion_coverage_summary_flags_endpoint_clamping(self):
        setup = Setup(
            wavelength_start_nm=400,
            wavelength_end_nm=700,
            film_layers=[{"name": "wide", "thickness_nm": 100,
                          "dispersion": [[380, 1.8, 0.0], [780, 1.7, 0.0]]}],
            substrate_dispersion=[[450, 0.2, 3.0], [650, 0.4, 4.0]],
        )
        summary = dispersion_coverage_summary(setup)
        self.assertEqual(summary[0]["material"], "film_layers[0].wide")
        self.assertTrue(summary[0]["covers_requested_range"])
        self.assertFalse(summary[0]["endpoint_clamp_below"])
        self.assertFalse(summary[0]["endpoint_clamp_above"])
        self.assertEqual(summary[1]["material"], "substrate")
        self.assertFalse(summary[1]["covers_requested_range"])
        self.assertTrue(summary[1]["endpoint_clamp_below"])
        self.assertTrue(summary[1]["endpoint_clamp_above"])

    def test_spectra_energy_balance_and_absorption_split(self):
        setup = Setup(film_layers=[{"name": "absorbing", "n_real": 1.8, "n_imag": 0.05, "thickness_nm": 500}])
        rows = tmm_spectrum(setup, [450, 550, 650], 30)
        for row in rows:
            self.assertGreater(row["absorptance_finite_film_layers_unpolarized"], 0)
            self.assertLess(row["energy_balance_error_s"], 1e-12)
            self.assertLess(row["energy_balance_error_p"], 1e-12)
            self.assertAlmostEqual(
                row["reflectance_film_unpolarized"]
                + row["absorptance_finite_film_layers_unpolarized"]
                + row["absorptance_substrate_unpolarized"],
                1.0,
                places=10,
            )
            self.assertAlmostEqual(
                row["transmittance_into_substrate_unpolarized"],
                row["absorptance_substrate_unpolarized"],
                places=10,
            )
            self.assertAlmostEqual(
                row["reflectance_film_unpolarized"]
                + row["absorptance_finite_film_layers_unpolarized"]
                + row["transmittance_into_substrate_unpolarized"],
                1.0,
                places=10,
            )

    def test_substrate_dispersion_changes_coated_and_bare_spectra(self):
        wavelengths = [400, 500, 600, 700]
        constant = tmm_spectrum(Setup(), wavelengths, 30)
        dispersive_setup = Setup(substrate_dispersion=[
            [380, 0.25, 2.8], [500, 0.35, 3.5], [650, 0.45, 4.2], [780, 0.55, 4.8]
        ])
        dispersive = tmm_spectrum(dispersive_setup, wavelengths, 30)
        coated_delta = max(abs(a["reflectance_film_unpolarized"] - b["reflectance_film_unpolarized"])
                           for a, b in zip(constant, dispersive))
        bare_delta = max(abs(a["reflectance_bare_mirror_unpolarized"] - b["reflectance_bare_mirror_unpolarized"])
                         for a, b in zip(constant, dispersive))
        self.assertGreater(coated_delta, 1e-4)
        self.assertGreater(bare_delta, 1e-4)

    def test_on_axis_camera_cube_face_sees_both_mirror_zones(self):
        setup = Setup()
        self.assertEqual(setup.camera_x_mm, 0.0)
        face = mirror_facing_center(setup, [setup.object_x_mm, setup.object_y_mm, setup.object_height_mm])
        self.assertAlmostEqual(face[1], setup.object_y_mm - setup.object_depth_mm / 2)
        fractions = object_patch_region_fractions(setup, face)
        self.assertGreater(fractions["film"], 0.4)
        self.assertGreater(fractions["bare_mirror"], 0.4)
        self.assertAlmostEqual(fractions["miss"], 0.0, places=6)

    def test_partial_waves_reconstruct_coherent_film_reflectance(self):
        rows = tmm_spectrum(Setup(), [450, 550, 650], 22.6)
        for row in rows:
            self.assertAlmostEqual(
                row["reflectance_film_front_unpolarized"]
                + row["reflectance_film_transmit_reflect_unpolarized"]
                + row["reflectance_film_interference_unpolarized"],
                row["reflectance_film_unpolarized"],
                places=8,
            )
            self.assertGreater(row["reflectance_film_transmit_reflect_unpolarized"],
                               row["reflectance_film_front_unpolarized"])

    def test_camera_images_follow_face_area(self):
        material = {
            "wavelength_nm": 560,
            "reflectance_film_unpolarized": 0.99,
            "reflectance_film_front_unpolarized": 0.06,
            "reflectance_film_transmit_reflect_unpolarized": 0.70,
            "reflectance_film_interference_unpolarized": 0.23,
            "reflectance_bare_mirror_unpolarized": 0.80,
        }
        film = [dict(material)]
        bare = [dict(material, reflectance_bare_mirror_unpolarized=0.965)]
        rows = compose_camera_images(film, bare, {"film": 0.5, "bare_mirror": 0.5, "miss": 0.0})
        self.assertAlmostEqual(rows[0]["reflectance_image_mirror"], 0.4825)
        self.assertAlmostEqual(rows[0]["reflectance_image_film_reflection"], 0.03)
        self.assertAlmostEqual(rows[0]["reflectance_image_film_transmit_reflect"], 0.35)
        self.assertAlmostEqual(rows[0]["reflectance_camera_spectrum"], 0.4825 + 0.495)

    def test_configured_polymer_stack_is_a_visible_high_reflector(self):
        setup = load_setup(Path(__file__).resolve().parents[1] / "legacy" / "optical_model_input.json")
        self.assertEqual([layer["name"] for layer in setup.film_layers], ["PEI", "PDMS"] * 5)
        self.assertTrue(all(layer.get("dispersion") for layer in setup.film_layers))
        rows = tmm_spectrum(setup, [560], 22.62)
        self.assertGreater(rows[0]["reflectance_film_unpolarized"], 0.98)
        self.assertGreater(rows[0]["reflectance_film_unpolarized"],
                           rows[0]["reflectance_bare_mirror_unpolarized"])

    def test_rgb_uses_pupil_weighted_observed_spectrum(self):
        curves = [[500, 1], [600, 1]]
        inputs = {
            "illuminant_spd": curves,
            "object_reflectance": curves,
            "camera_sensitivity": {"R": curves, "G": curves, "B": curves},
        }
        rows = [
            {"wavelength_nm": 500, "reflectance_film_unpolarized": 0.8,
             "reflectance_bare_mirror_unpolarized": 0.6, "reflectance_observed_pupil_weighted": 0.35},
            {"wavelength_nm": 600, "reflectance_film_unpolarized": 0.8,
             "reflectance_bare_mirror_unpolarized": 0.6, "reflectance_observed_pupil_weighted": 0.35},
        ]
        result = rgb_response(rows, inputs, "film")
        self.assertAlmostEqual(result["observed"]["R"], 0.35 / 0.8)
        self.assertLess(result["observed"]["R"], result["film"]["R"])

        curves = [[380, 0], [450, 0.4], [550, 1], [650, 0.6], [780, 0]]
        inputs = {
            "illuminant_spd": [[380, 1], [780, 1]],
            "object_reflectance": [[380, 0.5], [780, 0.5]],
            "camera_sensitivity": {"R": curves, "G": curves, "B": curves},
        }
        rows = tmm_spectrum(Setup(), [380, 450, 550, 650, 780], 28)
        film = rgb_response(rows, inputs, "film")
        bare = rgb_response(rows, inputs, "bare_mirror")
        self.assertEqual(film["observed"], film["film"])
        self.assertEqual(bare["observed"], bare["bare_mirror"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
