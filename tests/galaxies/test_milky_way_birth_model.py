"""Unit checks for the overlapping-alpha Milky Way birth model."""

import csv
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from popkin.config import MilkyWayConfig, model_defaults
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.birth_chemistry import (
    SOLAR_Z, YoungDiskMetallicity, _MDF_TABLE, _copula_for_radial_cdf, metallicity_marginal,
)
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile, WeightedBirthRadialCDF


class MilkyWayBirthModelTests(unittest.TestCase):
    def test_configured_sfh_and_radial_priors_drive_model_and_are_copied(self):
        default_rates = model_defaults.milky_way_disk_sfr_msun_per_year["low_alpha_disk"]
        configured_rates = (1.9,) + (0.5,) * 12
        fractions = (.05, .10, .35, .25, .15, .07, .03)
        settings = MilkyWayConfig(
            disk_star_formation_rate={"low_alpha_disk": configured_rates},
            birth_radial_fractions={"low_alpha_disk": {(0., 1.): fractions}},
        )
        galaxy = MilkyWay(milky_way_config=settings, bulge_transfer_fraction=0.)
        self.assertEqual(galaxy.low_alpha_disk.sfr_bins.tolist(), list(configured_rates))
        self.assertEqual(galaxy.high_alpha_disk.sfr_bins.tolist(),
                         list(model_defaults.milky_way_disk_sfr_msun_per_year["high_alpha_disk"]))
        self.assertEqual(galaxy.config.birth_radial_fractions["low_alpha_disk"][(0., 1.)], fractions)
        self.assertNotEqual(galaxy.low_alpha_disk.formed_mass,
                            np.dot(default_rates, np.diff(model_defaults.milky_way_sfh_edges_gyr)) * 1e9)
        with self.assertRaisesRegex(ValueError, "summing to one"):
            MilkyWayConfig(birth_radial_fractions={"low_alpha_disk": {(0., 1.): (.5,) * 7}})
        with self.assertRaisesRegex(ValueError, "13 finite non-negative"):
            MilkyWayConfig(disk_star_formation_rate={"low_alpha_disk": (1., 2.)})

    def test_disk_sfh_mass_is_the_integral_of_adopted_rates(self):
        galaxy = MilkyWay(bulge_transfer_fraction=0.)
        widths = np.diff(model_defaults.milky_way_sfh_edges_gyr)
        expected_masses = {"low_alpha_disk": 18.0189538e9,
                           "high_alpha_disk": 32.8392003e9}
        for sequence, component in (
            ("low_alpha_disk", galaxy.low_alpha_disk),
            ("high_alpha_disk", galaxy.high_alpha_disk),
        ):
            expected = np.dot(model_defaults.milky_way_disk_sfr_msun_per_year[sequence], widths) * 1e9
            self.assertAlmostEqual(component.formed_mass, expected, places=2)
            # The input rates are rounded from the full-precision FITS rebinning.
            self.assertAlmostEqual(component.formed_mass, expected_masses[sequence], delta=2e3)
        self.assertEqual(galaxy.low_alpha_disk.sfr(0.5), 1.9)
        self.assertEqual(galaxy.high_alpha_disk.sfr(0.5), 0.0)
        self.assertGreater(galaxy.low_alpha_disk.sfr(3.5), 0.0)
        self.assertGreater(galaxy.high_alpha_disk.sfr(3.5), 0.0)

    def test_model_supports_13_gyr_and_overlapping_sequences(self):
        galaxy = MilkyWay()
        self.assertEqual(model_defaults.MILKY_WAY_AGE, 13.0)
        self.assertAlmostEqual(galaxy.high_alpha_disk.sfr(11.5), 8.155974)
        self.assertAlmostEqual(galaxy.high_alpha_disk.sfr(12.5), 2.9456605)
        self.assertAlmostEqual(galaxy.low_alpha_disk.sfr(11.5), 0.2318311)
        self.assertAlmostEqual(galaxy.low_alpha_disk.sfr(12.5), 0.1390470)
        self.assertEqual(galaxy.bulge.sfr(11.999), 0.0)
        self.assertAlmostEqual(galaxy.bulge.sfr(12.0), 2.9456605)
        self.assertEqual(galaxy.bulge.sfr(13.001), 0.0)
        self.assertFalse(hasattr(galaxy.low_alpha_disk, "Rd"))
        self.assertFalse(hasattr(galaxy.high_alpha_disk, "zd"))

    def test_bulge_transfer_conserves_mass_for_the_full_and_narrow_mdfs(self):
        for bounds in ((1e-4, .06), (.01, .02), (.002, .003)):
            reference = MilkyWay(Z=bounds, bulge_transfer_fraction=0.)
            self.assertEqual(reference.bulge.formed_mass, 0.)
            for eta in (.2, .5):
                galaxy = MilkyWay(Z=bounds, bulge_transfer_fraction=eta)
                self.assertAlmostEqual(galaxy.formed_mass, reference.formed_mass, delta=1e-4)
                for interval in ((0., 11.), (11., 12.), (12., 13.), (0., 13.)):
                    expected = sum(w.formed_mass_between(*interval) for w in reference.population_birth_windows())
                    actual = sum(w.formed_mass_between(*interval) for w in galaxy.population_birth_windows())
                    self.assertAlmostEqual(actual, expected, delta=1e-4)
        def oldest_tracer_share(bounds):
            windows = MilkyWay(Z=bounds).population_birth_windows()
            bulge = next(w for w in windows if w.origin == "bulge")
            disk = next(w for w in windows if w.origin == "high_alpha_disk" and w.tau_min == 12.)
            return bulge.formed_mass / (bulge.formed_mass + disk.formed_mass)

        full = oldest_tracer_share((1e-4, .06))
        self.assertAlmostEqual(full, .5)
        self.assertGreater(oldest_tracer_share((.01, .02)), full)
        self.assertLess(oldest_tracer_share((.002, .003)), full)
        with self.assertRaisesRegex(ValueError, "maximum.*0–2 kpc annulus"):
            MilkyWay(bulge_transfer_fraction=1.).population_birth_windows()
        for invalid in (-.1, 1.1, True, np.nan):
            with self.assertRaisesRegex(ValueError, "bulge_transfer_fraction"):
                MilkyWay(bulge_transfer_fraction=invalid)

    def test_disk_radial_cdf_reproduces_empirical_ring_probabilities(self):
        edges = model_defaults.milky_way_birth_radius_edges_kpc
        for sequence, epochs in model_defaults.milky_way_birth_radial_fractions.items():
            qdf = model_defaults.milky_way_disk_qdf_parameters[sequence]
            for epoch, fractions in epochs.items():
                profile = DiskBirthRadialProfile(edges, fractions, qdf[epoch]["hr"])
                observed = np.diff(profile.cdf(np.asarray(edges)))
                np.testing.assert_allclose(observed, fractions, atol=2e-6, rtol=0)
                samples = profile.sample(20_000, np.random.default_rng(41))
                self.assertTrue(np.all((samples >= profile.support[0]) & (samples <= profile.support[1])))
                np.testing.assert_allclose(profile.cdf(profile.ppf(np.linspace(.01, .99, 20))),
                                           np.linspace(.01, .99, 20), atol=1e-8)

    def test_radial_truncation_renormalizes_inside_the_requested_domain(self):
        edges = model_defaults.milky_way_birth_radius_edges_kpc
        fractions = model_defaults.milky_way_birth_radial_fractions["low_alpha_disk"][(3., 5.)]
        profile = DiskBirthRadialProfile(edges, fractions, 3.53, r_max=10.)
        self.assertEqual(profile.support[1], 10.)
        self.assertAlmostEqual(profile.cdf(10.), 1.0)
        self.assertGreater(profile.cdf(8.), 0.0)

    def test_weighted_qdf_radial_cdf_has_matching_forward_and_inverse_maps(self):
        rng = np.random.default_rng(17)
        radii = rng.uniform(.1, 20., 50_000)
        weights = np.where(radii < 7., 2., .5)
        profile = WeightedBirthRadialCDF(radii, weights, (.1, 20.), bins=1024)
        quantiles = np.linspace(.01, .99, 99)
        np.testing.assert_allclose(profile.cdf(profile.ppf(quantiles)), quantiles, atol=2e-3)
        self.assertLess(profile.ppf(.5), 7.)
        self.assertAlmostEqual(profile.cdf(.1), 0.)
        self.assertAlmostEqual(profile.cdf(20.), 1.)

    def test_metallicity_marginal_normalizes(self):
        marginal = metallicity_marginal("low_alpha_disk", 3.5)
        low, high = marginal.support
        np.testing.assert_allclose(marginal.cdf([low, high]), [0., 1.])
        quantiles = np.linspace(.001, .999, 1000)
        np.testing.assert_allclose(marginal.cdf(marginal.ppf(quantiles)), quantiles, atol=1e-10)
        Z = SOLAR_Z * 10.0 ** marginal.ppf(np.array([.1, .5, .9]))
        self.assertTrue(np.all(np.diff(Z) > 0.))
        self.assertTrue(np.all(marginal.metallicity_pdf(Z) > 0.))

    def test_copula_refits_after_radius_or_mdf_changes(self):
        sequence, epoch = "high_alpha_disk", (3., 5.)
        key = (sequence, *epoch)
        inner = DiskBirthRadialProfile([0., 6., 12.], [.8, .2], hr=4., r_max=12.)
        outer = DiskBirthRadialProfile([0., 6., 12.], [.5, .5], hr=4., r_max=12.)
        base, target, achieved = _copula_for_radial_cdf(sequence, epoch, inner)
        new_radial, _, achieved_radial = _copula_for_radial_cdf(sequence, epoch, outer)
        rows = _MDF_TABLE[key]
        wider_mdf = tuple((lo * 1.5, hi * 1.5, p) for lo, hi, p in rows)
        with patch.dict(_MDF_TABLE, {key: wider_mdf}):
            new_mdf, _, achieved_mdf = _copula_for_radial_cdf(sequence, epoch, inner)
        np.testing.assert_allclose([achieved, achieved_radial, achieved_mdf], target, atol=1e-9)
        self.assertNotAlmostEqual(base.rho, new_radial.rho, places=3)
        self.assertLess(abs(new_mdf.rho), abs(base.rho))

    def test_user_metallicity_gradients_preserve_other_windows(self):
        sequence = "high_alpha_disk"
        defaults = model_defaults.milky_way_birth_metallicity_gradients[sequence]
        galaxy = MilkyWay(metallicity_gradients={sequence: {(3., 5.): .025}})
        gradients = galaxy._birth_metallicity_gradients[sequence]
        self.assertEqual(gradients[5., 7.], defaults[5., 7.])
        radial = DiskBirthRadialProfile([0., 6., 12.], [.8, .2], hr=4., r_max=12.)
        base = metallicity_marginal(sequence, 4.)
        fitted, _, realized = _copula_for_radial_cdf(sequence, (3., 5.), radial, gradients[3., 5.])
        self.assertGreater(fitted.rho, 0.)
        self.assertAlmostEqual(realized, .025, places=9)
        np.testing.assert_allclose(base.probabilities, fitted.probabilities)
        with self.assertRaisesRegex(ValueError, "configured age-window"):
            MilkyWay(metallicity_gradients={sequence: {(0., 1.): -.05}})

    def test_young_gradient_can_be_flat_or_positive(self):
        edges = np.array([4., 8., 12.])
        probability = np.array([.5, .5])
        metal = np.full(2000, SOLAR_Z * 10.**.15)
        for gradient, limits in ((0., (7.8, 8.2)), (.074, (9.8, 10.3))):
            model = YoungDiskMetallicity(edges, probability, gradient)
            sample = model.sample_radius(metal, np.random.default_rng(12))
            self.assertTrue(limits[0] < sample.mean() < limits[1])
            self.assertGreater(model.metallicity_pdf(metal[:1]).item(), 0.)

    def test_disk_chemistry_matches_published_age_tables(self):
        source = Path(__file__).resolve().parents[2] / 'validation' / 'galaxies' / 'data'
        histograms = defaultdict(list)
        with (source/'Disk_Birth_Metallicity_Bins.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                key = (row['alpha'], float(row['tau_lo_gyr']), float(row['tau_hi_gyr']))
                histograms[key].append(tuple(float(row[k]) for k in ('MH_lo', 'MH_hi', 'probability')))
        with (source/'Disk_Birth_Chemistry.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                key = (row['alpha'], float(row['tau_lo_gyr']), float(row['tau_hi_gyr']))
                alpha, lo, hi = key
                with self.subTest(alpha=alpha, age=(lo, hi)):
                    model = metallicity_marginal(f'{alpha}_alpha_disk', (lo + hi)/2.)
                    stored = np.array(histograms.pop(key))
                    np.testing.assert_allclose(model.bins, stored[:, :2], atol=1.e-12)
                    np.testing.assert_allclose(model.probabilities, stored[:, 2], atol=1.e-10)
                    self.assertEqual(model_defaults.milky_way_birth_metallicity_gradients[
                        f'{alpha}_alpha_disk'][lo, hi], float(row['target_slope_dex_per_kpc']))
                    self.assertAlmostEqual(model.probabilities @ model.bins.mean(axis=1),
                                           float(row['mean_MH']), places=7)
        self.assertFalse(histograms)

    def test_track_metallicities_return_a_normalized_proposal(self):
        galaxy = MilkyWay(Z=(1e-4, .06))
        values, density = galaxy.sample_track_metallicities(20_000, rng=2026)
        self.assertTrue(np.all((values >= 1e-4) & (values <= .06)))
        self.assertTrue(np.all(np.isfinite(density) & (density > 0.)))
        # Sampling probability is proportional to the adopted formed mass;
        # current-mass normalization remains a separate component attribute.
        self.assertEqual(galaxy.low_alpha_disk.present_mass, None)
        self.assertIsNone(galaxy.bulge.present_mass)

    def test_narrow_metallicity_interval_uses_the_same_history_weighted_proposal(self):
        galaxy = MilkyWay(Z=(.01, .02))
        values, density = galaxy.sample_track_metallicities(5_000, rng=2027)
        self.assertTrue(np.all((values >= .01) & (values <= .02)))
        self.assertTrue(np.all(np.isfinite(density) & (density > 0.0)))


if __name__ == "__main__":
    unittest.main()
