"""Blackbody photometry tests; run directly or with unittest discovery."""

from importlib.util import find_spec
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from astropy import units as u

if find_spec("pyphot") is not None:
    from popkin.observables.photometry import (
        BlackbodyPhotometry, DEFAULT_BANDS, FLUX_UNIT, PhotometryResult,
    )
else:
    BlackbodyPhotometry = None


def component(name="WD", temperature=100000, radius=0.01):
    return {"name": name, "temperature": temperature, "radius": radius}


@unittest.skipIf(BlackbodyPhotometry is None, "optional pyphot dependency is not installed")
class TestBlackbodyPhotometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calculator = BlackbodyPhotometry(n_wavelength=2048)

    def test_single_component_total_equals_component(self):
        result = self.calculator.calculate(component())
        self.assertIsInstance(result, PhotometryResult)
        self.assertEqual(tuple(result.magnitudes), DEFAULT_BANDS)
        for band in DEFAULT_BANDS:
            self.assertIsInstance(result.magnitudes[band]["WD"], float)
            self.assertEqual(result.magnitudes[band]["total"], result.magnitudes[band]["WD"])
            np.testing.assert_array_equal(
                result.band_fluxes[band]["total"].to_value(FLUX_UNIT),
                result.band_fluxes[band]["WD"].to_value(FLUX_UNIT),
            )

    def test_two_components_add_flux(self):
        result = self.calculator.calculate(component(), component("GB", 3500, 100))
        for band in DEFAULT_BANDS:
            fluxes = result.band_fluxes[band]
            np.testing.assert_allclose(
                fluxes["total"].to_value(FLUX_UNIT),
                (fluxes["WD"] + fluxes["GB"]).to_value(FLUX_UNIT), rtol=1e-14,
            )

    def test_arbitrary_names_and_more_than_two_components(self):
        result = self.calculator.calculate(
            component(), component("GB", 3500, 100),
            component("wd_acc_component", 50000, 0.001),
            component("another_region", 10000, 0.02),
        )
        for band in DEFAULT_BANDS:
            fluxes = result.band_fluxes[band]
            self.assertEqual(set(fluxes), {"WD", "GB", "wd_acc_component", "another_region", "total"})
            expected = sum(fluxes[name] for name in fluxes if name != "total")
            np.testing.assert_allclose(fluxes["total"].value, expected.value, rtol=1e-14)

    def test_identical_components_brighten_by_log_two(self):
        result = self.calculator.calculate(component("A"), component("B"))
        for band in DEFAULT_BANDS:
            self.assertAlmostEqual(
                result.magnitudes[band]["total"] - result.magnitudes[band]["A"],
                -2.5 * np.log10(2), places=12,
            )

    def test_radius_scaling(self):
        result = self.calculator.calculate(component("A"), component("B", radius=0.02))
        for band in DEFAULT_BANDS:
            self.assertAlmostEqual(
                result.magnitudes[band]["B"] - result.magnitudes[band]["A"],
                -5 * np.log10(2), places=12,
            )

    def test_equivalent_units(self):
        result = self.calculator.calculate(
            component("A", 100000, 0.01),
            component("B", 100 * u.kK, (0.01 * u.Rsun).to(u.m)),
        )
        for band in DEFAULT_BANDS:
            self.assertAlmostEqual(result.magnitudes[band]["A"], result.magnitudes[band]["B"], places=12)

    def test_rejects_multidimensional_arrays(self):
        for field in ("temperature", "radius"):
            for shape in ((2, 1), (1, 8), (2, 2)):
                item = component()
                item[field] = np.ones(shape) * (10000 if field == "temperature" else 0.01)
                with self.subTest(field=field, shape=shape):
                    with self.assertRaisesRegex(ValueError, "one-dimensional"):
                        self.calculator.calculate(item, component("GB", 3500, [50, 80]))

    def test_scalar_and_single_element_arrays_expand_to_population(self):
        result = self.calculator.calculate(
            component("WD", np.linspace(20000, 100000, 8) * u.K, [0.01]),
            component("GB", 3500, np.array([100]) * u.Rsun),
        )
        for band in DEFAULT_BANDS:
            for name in ("WD", "GB", "total"):
                self.assertEqual(result.magnitudes[band][name].shape, (8,))
                self.assertEqual(result.band_fluxes[band][name].shape, (8,))
            np.testing.assert_array_equal(
                result.magnitudes[band]["GB"],
                np.full(8, result.magnitudes[band]["GB"][0]),
            )

    def test_single_element_arrays_preserve_one_dimensional_output(self):
        result = self.calculator.calculate(component(temperature=[100000], radius=[0.01]))
        for band in DEFAULT_BANDS:
            self.assertEqual(result.magnitudes[band]["total"].shape, (1,))

    def test_rejects_empty_arrays(self):
        for name in ("WD", "GB"):
            for field in ("temperature", "radius"):
                items = [component(), component("GB", 3500, 100)]
                item = items[0 if name == "WD" else 1]
                item[field] = []
                with self.subTest(name=name, field=field):
                    with self.assertRaisesRegex(ValueError, f"{name!r} {field}.*empty"):
                        self.calculator.calculate(*items)

    def test_array_results_equal_individual_systems(self):
        temperatures = np.array([20000, 80000, 100000])
        radii = np.array([0.01, 0.02, 0.03])
        array = self.calculator.calculate(component("WD", temperatures, radii), component("GB", 3500, 100))
        for index, (temperature, radius) in enumerate(zip(temperatures, radii)):
            scalar = self.calculator.calculate(component("WD", temperature, radius), component("GB", 3500, 100))
            for band in DEFAULT_BANDS:
                self.assertAlmostEqual(array.magnitudes[band]["total"][index], scalar.magnitudes[band]["total"], places=12)

    def test_default_systems(self):
        self.assertEqual(self.calculator.systems["GALEX_FUV"], "AB")
        self.assertEqual(self.calculator.systems["GALEX_NUV"], "AB")
        for band in DEFAULT_BANDS[2:]:
            self.assertEqual(self.calculator.systems[band], "Vega")

    def test_system_override_and_single_filter(self):
        calculator = BlackbodyPhotometry(bands="Gaia_G", systems="AB", n_wavelength=2048)
        result = calculator.calculate(component())
        self.assertEqual(result.systems, {"Gaia_G": "AB"})
        self.assertEqual(tuple(result.magnitudes), ("Gaia_G",))
        reference = self.calculator.calculate(component())
        np.testing.assert_allclose(
            result.band_fluxes["Gaia_G"]["total"].value,
            reference.band_fluxes["Gaia_G"]["total"].value, rtol=1e-14,
        )

    def test_filter_outside_default_eight(self):
        band = "2MASS_J"
        calculator = BlackbodyPhotometry(bands=band, n_wavelength=2048)
        self.assertTrue(np.isfinite(calculator.calculate(component()).magnitudes[band]["total"]))

    def test_result_systems_are_independent(self):
        result = self.calculator.calculate(component())
        result.systems["GALEX_FUV"] = "changed"
        self.assertEqual(self.calculator.systems["GALEX_FUV"], "AB")

    def test_requires_at_least_one_component(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.calculator.calculate()

    def test_requires_mappings(self):
        for value in (None, 1, "WD", [component()]):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "mapping"):
                self.calculator.calculate(value)

    def test_missing_keys_and_invalid_names(self):
        for key in ("name", "temperature", "radius"):
            item = component()
            item.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "missing"):
                self.calculator.calculate(item)
        for name in ("", "  ", None, 1):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "name"):
                self.calculator.calculate(component(name=name))

    def test_duplicate_and_reserved_names(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.calculator.calculate(component(), component())
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.calculator.calculate(component(name="total"))

    def test_rejects_nonpositive_or_nonfinite_values(self):
        for key in ("temperature", "radius"):
            for value in (0, -1, np.nan, np.inf):
                item = component()
                item[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "positive"):
                    self.calculator.calculate(item)

    def test_rejects_incompatible_units(self):
        for key in ("temperature", "radius"):
            item = component()
            item[key] = 1 * u.s
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "invalid"):
                self.calculator.calculate(item)

    def test_rejects_complex_values_instead_of_discarding_imaginary_part(self):
        for key, unit in (("temperature", u.K), ("radius", u.Rsun)):
            for value in (
                1 + 2j,
                np.array(1 + 2j),
                np.array([1 + 2j]),
                np.array([1 + 2j]) * unit,
            ):
                item = component()
                item[key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, "invalid"):
                        self.calculator.calculate(item)

    def test_rejects_mismatched_lengths_across_all_fields(self):
        fields = ((0, "temperature"), (0, "radius"), (1, "temperature"), (1, "radius"))
        for first in range(len(fields)):
            for second in range(first + 1, len(fields)):
                items = [component(), component("GB", 3500, 100)]
                for position, size in ((first, 8), (second, 2)):
                    index, field = fields[position]
                    items[index][field] = np.full(size, items[index][field])
                with self.subTest(first=fields[first], second=fields[second]):
                    with self.assertRaises(ValueError) as caught:
                        self.calculator.calculate(*items)
                    source_index, source_field = fields[first]
                    index, field = fields[second]
                    message = str(caught.exception)
                    self.assertIn(f"{items[index]['name']!r} {field} has 2 values", message)
                    self.assertIn(f"expected 8 to match component {items[source_index]['name']!r} {source_field}", message)

    def test_constructor_validation(self):
        cases = (
            ({"bands": []}, "at least one"),
            ({"bands": ["GALEX_FUV", "GALEX_FUV"]}, "duplicate"),
            ({"bands": "not_a_filter"}, "Unknown"),
            ({"chunk_size": 0}, "chunk_size"),
            ({"n_wavelength": 127}, "n_wavelength"),
            ({"n_wavelength": True}, "n_wavelength"),
            ({"systems": "invalid"}, "magnitude system"),
            ({"bands": "GALEX_FUV", "systems": {"Gaia_G": "AB"}}, "not selected"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, message):
                BlackbodyPhotometry(**arguments)


@unittest.skipIf(BlackbodyPhotometry is None, "optional pyphot dependency is not installed")
class TestAutomaticTemperatureLookup(unittest.TestCase):
    def setUp(self):
        self.calculator = BlackbodyPhotometry(n_wavelength=512)
        self.temperatures = np.geomspace(2000, 200000, 4097)

    def test_small_population_uses_direct_integration(self):
        with patch.object(self.calculator, "_lookup_surface_band_fluxes") as lookup:
            self.calculator.calculate(component())
        lookup.assert_not_called()

    def test_large_population_matches_direct_integration(self):
        with patch.object(
            self.calculator, "_lookup_surface_band_fluxes",
            wraps=self.calculator._lookup_surface_band_fluxes,
        ) as lookup:
            actual = self.calculator._surface_band_fluxes(self.temperatures)
        lookup.assert_called_once()
        expected = self.calculator._integrate_surface_band_fluxes(self.temperatures)
        error = np.max(np.abs(np.log(actual) - np.log(expected))) * 2.5 / np.log(10)
        self.assertLess(error, 0.001)

    def test_repeated_calls_build_independent_tables(self):
        with patch.object(
            self.calculator, "_lookup_surface_band_fluxes",
            wraps=self.calculator._lookup_surface_band_fluxes,
        ) as lookup:
            first = self.calculator._surface_band_fluxes(self.temperatures)
            second = self.calculator._surface_band_fluxes(self.temperatures)
        self.assertEqual(lookup.call_count, 2)
        np.testing.assert_array_equal(first, second)

    def test_new_temperature_range_is_not_extrapolated(self):
        self.calculator._surface_band_fluxes(self.temperatures)
        new_temperatures = self.temperatures * 2
        actual = self.calculator._surface_band_fluxes(new_temperatures)
        indices = np.array([0, 1000, 3000, 4096])
        expected = self.calculator._integrate_surface_band_fluxes(new_temperatures[indices])
        error = np.max(np.abs(np.log(actual[:, indices]) - np.log(expected))) * 2.5 / np.log(10)
        self.assertLess(error, 0.001)

    def test_unsuitable_table_falls_back_to_direct_integration(self):
        with patch.object(self.calculator, "_lookup_surface_band_fluxes", return_value=None):
            actual = self.calculator._surface_band_fluxes(self.temperatures)
        expected = self.calculator._integrate_surface_band_fluxes(self.temperatures)
        np.testing.assert_array_equal(actual, expected)

    def test_lookup_refines_when_coarse_grid_is_inaccurate(self):
        with patch("popkin.observables.photometry._LOOKUP_GRID_SIZE", 32):
            actual = self.calculator._lookup_surface_band_fluxes(self.temperatures)
        self.assertIsNotNone(actual)
        expected = self.calculator._integrate_surface_band_fluxes(self.temperatures)
        error = np.max(np.abs(np.log(actual) - np.log(expected))) * 2.5 / np.log(10)
        self.assertLess(error, 0.001)

    def test_lookup_refuses_unvalidated_coarse_table(self):
        with patch("popkin.observables.photometry._LOOKUP_GRID_SIZE", 8):
            with patch("popkin.observables.photometry._LOOKUP_MAX_GRID_SIZE", 8):
                self.assertIsNone(self.calculator._lookup_surface_band_fluxes(self.temperatures))

    def test_lookup_does_not_interpolate_zero_fluxes(self):
        def zero_fluxes(temperatures):
            return np.zeros((len(self.calculator.bands), len(temperatures)))
        with patch.object(self.calculator, "_integrate_surface_band_fluxes", side_effect=zero_fluxes):
            self.assertIsNone(self.calculator._lookup_surface_band_fluxes(self.temperatures))

    def test_lookup_preserves_input_order_and_duplicates(self):
        temperatures = np.concatenate((self.temperatures[::-1], self.temperatures[:5]))
        actual = self.calculator._surface_band_fluxes(temperatures)
        indices = np.array([0, 17, 1234, 4096, 4097, 4101])
        expected = self.calculator._integrate_surface_band_fluxes(temperatures[indices])
        error = np.max(np.abs(np.log(actual[:, indices]) - np.log(expected))) * 2.5 / np.log(10)
        self.assertLess(error, 0.001)
        np.testing.assert_array_equal(actual[:, 4097:], actual[:, 4092:4097][:, ::-1])


class TestOptionalPhotometryImport(unittest.TestCase):
    def test_observables_import_does_not_require_pyphot(self):
        code = (
            "import builtins\n"
            "original_import = builtins.__import__\n"
            "def guarded_import(name, *args, **kwargs):\n"
            "    if name == 'pyphot' or name.startswith('pyphot.'):\n"
            "        raise AssertionError('unexpected eager pyphot import')\n"
            "    return original_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guarded_import\n"
            "import popkin.observables\n"
        )
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        completed = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
