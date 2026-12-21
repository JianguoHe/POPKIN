"""Integration tests for the Milky Way Agama birth-sampling route."""

import importlib.util
import pickle
import unittest
import warnings
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtr
from scipy.stats import ks_2samp

from popkin.config import controls_default
from popkin.config.controls_default import metallicity_range_for_pop
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.agama_sampling import _DiskPotential, _agama_potential, _fit_guiding_radius_weights
from popkin.galaxies.MW.birth_chemistry import SOLAR_Z, metallicity_marginal
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.birth_sampling import _DONOR_KEY
from popkin.galaxies.MW.potential import TIME_UNIT_GYR, _background_parameters, galactic_orbit_potentials
from popkin.utils import population_metallicity_setup, population_track_metallicities


class MetallicitySettingTests(unittest.TestCase):
    def test_milky_way_rejects_invalid_model_parameters(self):
        for selection in (0., np.nan, True, (.003, .002), (.002,), (.002, 1.), [.002, .003]):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                MilkyWay(Z=selection)

    def test_milky_way_configuration_rejects_scalar(self):
        with self.assertRaisesRegex(ValueError, "tuple"):
            MilkyWay(Z=.01)
        with self.assertRaisesRegex(ValueError, "tuple"):
            population_metallicity_setup("milky_way", {"milky_way": .01})

    def test_milky_way_defaults_to_one_continuous_batch(self):
        setting = metallicity_range_for_pop["milky_way"]
        self.assertEqual(MilkyWay().Z, (.0001, .06))
        plan = population_metallicity_setup("milky_way", {})
        self.assertEqual(plan.mode, "continuous")
        self.assertEqual(plan.bounds, setting)
        self.assertEqual(plan.setting, setting)
        self.assertEqual(plan.batches[0].mode, "continuous")

    def test_non_galactic_runs_keep_separate_metallicities(self):
        none_plan = population_metallicity_setup(None, metallicity_range_for_pop)
        self.assertEqual(none_plan.mode, "discrete")
        self.assertEqual(none_plan.values, (.01, .02, .03))
        cosmos_plan = population_metallicity_setup("cosmos", {"cosmos": (.002, .003)})
        self.assertEqual(cosmos_plan.mode, "continuous")
        self.assertEqual(cosmos_plan.bounds, (.002, .003))

    def test_evolution_limits_keep_birth_metallicities_and_weights_intact(self):
        draws = (np.array([.00005, .02, .035235]), np.array([2., 30., 4.]))
        for index, expected in enumerate([
            (.00005, .0001, 2.), (.02, .02, 30.), (.035235, .03, 4.),
        ]):
            self.assertEqual(population_track_metallicities(index, None, draws), expected)


class QDFCalibrationRetryTests(unittest.TestCase):
    def test_retries_mass_loss_and_missing_annulus_then_reuses_accepted_draw(self):
        draw_sizes = []

        def sample(size):
            draw_sizes.append(size)
            phase_space = np.zeros((size, 6))
            phase_space[:, 0] = .5
            phase_space[:, 4] = 1.
            # The first draw misses mass, the second has the right total mass
            # but misses the outer annulus, and the third covers both annuli.
            mass = .8 if len(draw_sizes) == 1 else 1.
            if len(draw_sizes) == 3:
                phase_space[size // 2:, 0] = 1.5
            return phase_space, np.full(size, mass / size)

        def force(points):
            values = np.zeros_like(points)
            values[:, 0] = -1. / points[:, 0]
            return values

        agama = SimpleNamespace(GalaxyModel=lambda **kwargs: SimpleNamespace(sample=sample),
                                setRandomSeed=lambda seed: None)
        target = DiskBirthRadialProfile([0., 1., 2.], [.5, .5], 1., r_max=2.)
        _, profile, _ = _fit_guiding_radius_weights(
            agama, SimpleNamespace(force=force), SimpleNamespace(totalMass=lambda: 1.),
            1., target, 1, sequence="low_alpha_disk",
        )
        self.assertEqual(draw_sizes, [50_000, 100_000, 200_000])
        np.testing.assert_allclose(profile.cdf([1., 2.]), [.5, 1.], atol=1e-4, rtol=0.)


@unittest.skipUnless(importlib.util.find_spec("agama") and importlib.util.find_spec("galpy"),
                     "requires Agama and galpy")
class AgamaBirthIntegrationTests(unittest.TestCase):
    prepare_options = dict(bulge_spatial_grid=(16, 16))

    @classmethod
    def setUpClass(cls):
        cls.prepared = MilkyWay(Z=(.0001, .06))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls.prepared.prepare_birth_sampler(**cls.prepare_options)
        cls.origin_warnings = [warning for warning in caught
                               if "invalid value encountered in scalar divide" in str(warning.message)]

    def prepare(self, galaxy):
        # The sampler depends on potential/DF settings, so tests with different
        # metallicity cuts can share the prepared model.
        galaxy._birth_sampler = self.prepared._birth_sampler
        return galaxy

    def test_population_births_assign_shuffled_windows_with_restricted_metallicity(self):
        galaxy = self.prepare(MilkyWay(Z=(.002, .003)))
        births, windows = galaxy.sample_population_births(20_000, rng=42)
        self.assertFalse(births.flags.writeable)
        self.assertTrue(np.all((births["Z"] >= .002) & (births["Z"] <= .003)))
        np.testing.assert_allclose(np.hypot(births["ini_x"], births["ini_y"]), births["ini_rho"])
        self.assertTrue(np.all(np.isfinite(births["ini_vT"])))
        masses = np.array([window.formed_mass for window in windows])
        counts = np.bincount(births["window"], minlength=len(windows))
        expected = len(births) * masses / masses.sum()
        split = np.array([w.tau_min == 12. and w.origin in ("bulge", "high_alpha_disk") for w in windows])
        np.testing.assert_allclose(counts[~split], expected[~split], atol=1., rtol=0)
        self.assertAlmostEqual(counts[split].sum(), expected[split].sum(), delta=1.)
        self.assertTrue(np.all(abs(counts[split] - expected[split]) < 5. * np.sqrt(expected[split])))
        # An ordered binary grid can put most of the total weight in its first
        # few rows. Those rows should still sample the same Galactic mixture.
        high_weight_block = np.bincount(births["window"][:2000], minlength=len(windows)) / 2000
        np.testing.assert_allclose(high_weight_block, masses / masses.sum(), atol=.035, rtol=0)

    def test_potential_matches_galpy(self):
        import agama
        from galpy.potential import MWPotential2014, evaluateRforces, evaluatezforces

        pot, length, speed = _agama_potential(agama, MWPotential2014, 8., 220.)
        R = np.array([0.02, 0.5, 1., 2., 3.125])
        z = np.array([0.01, 0.2, 0., 0.5, 1.])
        points = np.column_stack((R, np.zeros_like(R), z)) * (8. / length)
        force = pot.force(points)[:, [0, 2]] * (8. / length) / (220. / speed)**2
        expected = np.column_stack((evaluateRforces(MWPotential2014, R, z, use_physical=False),
                                    evaluatezforces(MWPotential2014, R, z, use_physical=False)))
        np.testing.assert_allclose(force, expected, rtol=2e-6, atol=1e-8)

    def test_historical_agama_backend_matches_the_orbit_clock_after_pickling(self):
        from galpy.potential import evaluateRforces, evaluatezforces

        overrides = {"disk_initial_mass_fraction": .45, "halo_initial_amplitude_fraction": .65}
        _, evolving = galactic_orbit_potentials(enable_evolving_background=True,
                                               evolving_background_parameters=overrides)
        params = tuple(sorted(_background_parameters(overrides).items()))
        radius = np.geomspace(.1, 25., 30)
        height = .15 * radius
        for tau in (.5, 6., 10., 12.):
            source = _DiskPotential(8., 220., (tau, params))
            source.model  # The cache must not be included in the serialized object.
            backend = pickle.loads(pickle.dumps(source))
            pot, length, speed, _ = backend.model
            points = np.column_stack((radius, np.zeros_like(radius), height)) / length
            forces = pot.force(points)[:, [0, 2]] * (8. / length) / (220. / speed)**2
            expected = np.column_stack([
                f(evolving, radius / 8., height / 8., t=-tau / TIME_UNIT_GYR, use_physical=False)
                for f in (evaluateRforces, evaluatezforces)
            ])
            np.testing.assert_allclose(forces, expected, rtol=3e-6, atol=1e-9)

    def test_evolving_birth_sampler_keeps_the_parent_mdf_and_donor_mass(self):
        galaxy = MilkyWay(Z=(.002, .02))
        galaxy.prepare_birth_sampler(enable_evolving_background=True, **self.prepare_options)
        sampler = galaxy._birth_sampler
        self.assertEqual(len(sampler.disks), 12)
        self.assertEqual(sampler.disks[_DONOR_KEY].phase_space.backend.snapshot[0], 12.)
        self.assertIs(sampler.disks[7].phase_space.backend, sampler.disks[2].phase_space.backend)
        self.assertIsNot(sampler.disks[5].phase_space.backend, sampler.disks[6].phase_space.backend)
        self.assertLess(max(d.diagnostics["max_cdf_error"] for d in sampler.disks.values()), .05)
        oldest = next(c for c in galaxy._birth_cohorts if c.window.origin == "high_alpha_disk"
                      and c.window.tau_min == 12.)
        original = metallicity_marginal("high_alpha_disk", 12.)
        np.testing.assert_allclose(oldest.marginal.probabilities, original.probabilities, atol=1e-14)
        self.assertNotEqual(oldest.marginal.rho, original.rho)
        self.assertAlmostEqual(sum(w.formed_mass for w in oldest.output_windows), oldest.window.formed_mass, delta=1e-5)
        births, _ = galaxy.sample_population_births(1024, rng=430)
        self.assertTrue(np.all((births["Z"] >= .002) & (births["Z"] <= .02)))
        self.assertTrue(np.isfinite(births["ini_vT"]).all())

    def test_conditional_samplers_cover_all_active_alpha_age_windows(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        disks = galaxy._birth_sampler.disks
        self.assertEqual(set(disks), set(range(12)))
        self.assertLess(max(disk.diagnostics["max_cdf_error"] for disk in disks.values()), .05)
        # These pairs share the same qDF and radial target, hence one sampler each.
        self.assertIs(disks[5], disks[6])
        self.assertIs(disks[7], disks[8])

    def test_static_sampler_uses_refitted_copulas(self):
        galaxy = self.prepared
        marginals = galaxy._birth_sampler.disk_marginals
        self.assertEqual(set(marginals), set(range(1, 12)))
        reference = metallicity_marginal("low_alpha_disk", 4.)
        fitted = marginals[2]
        self.assertNotAlmostEqual(fitted.rho, reference.rho, places=5)
        np.testing.assert_allclose(fitted.probabilities, reference.probabilities, atol=1e-14)
        for cohort in galaxy._birth_cohorts:
            if cohort.code == 0 and cohort.epoch_id == 2:
                self.assertIs(cohort.marginal, fitted)

    def test_user_gradient_reaches_prepared_disk_copula(self):
        sequence = "high_alpha_disk"
        galaxy = MilkyWay(metallicity_gradients={sequence: {(3., 5.): 0.}})
        galaxy._birth_sampler = self.prepared._birth_sampler
        galaxy.prepare_birth_sampler(**self.prepare_options)
        cohort = next(c for c in galaxy._birth_cohorts if c.window.origin == sequence
                      and c.window.tau_min == 3.)
        self.assertEqual(cohort.marginal.rho, 0.)
        self.assertLess(galaxy._birth_sampler.disk_marginals[8].rho, 0.)

    def test_action_calibration_matches_radial_targets_and_changes_fixed_radius_mix(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        edges = controls_default.milky_way_birth_radius_edges_kpc
        fractions = controls_default.milky_way_birth_radial_fractions["low_alpha_disk"][(3., 5.)]
        disk = galaxy._birth_sampler.disks[2]
        weight = disk.action_weight
        profile = disk.radial_profile
        target_cdf = np.cumsum(fractions)
        fitted_cdf = profile.cdf(edges[1:])
        np.testing.assert_allclose(fitted_cdf, target_cdf, atol=.03, rtol=0.)
        self.assertLess(disk.diagnostics["max_cdf_error"], .03)

        # At one fixed physical R, different v_phi imply different L_z and R_g,
        # so the calibrated DF must alter their relative sampling probability.
        lz_at_rguide = np.interp([6., 10.], weight.circular_radii_kpc, weight.circular_momenta)
        self.assertFalse(np.isclose(*weight.at_angular_momentum(lz_at_rguide), rtol=1e-3))

    def test_disk_phase_space_matches_fixed_radius_qdf(self):
        sampler = self.prepared._birth_sampler.disks[0].phase_space
        radii = np.tile([.001, 8.37], 5_000)
        values = sampler.sample(radii, rng=41)
        units = [sampler.length, sampler.speed, sampler.speed, sampler.speed]
        for radius in np.unique(radii):
            _, scales, lower, upper = sampler._local_proposal(np.array([radius]))
            bounds = np.stack((lower[0] * units, upper[0] * units), axis=1)
            reference = sampler.reference.sample(
                radius, 25_000, rng=51,
                z_bounds_kpc=bounds[0], vR_bounds_kms=bounds[1],
                vT_bounds_kms=bounds[2], vz_bounds_kms=bounds[3],
                _height_scale_kpc=scales[0, 0] * sampler.length,
            ).values
            actual = values[radii == radius]
            actual[:, 0] = np.abs(actual[:, 0])
            reference[:, 0] = np.abs(reference[:, 0])
            for candidate, target in zip(actual.T, reference.T, strict=True):
                self.assertLess(ks_2samp(candidate, target).statistic, .045)

    def test_births_follow_overlapping_sfh_and_return_continuous_chemistry(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        ages = np.r_[np.full(200, 3.5), np.full(20, .5), 13.0, 13.01]
        samples = galaxy.generate_star(ages, rng=42)
        self.assertTrue(samples["valid"][:-1].all())
        self.assertFalse(samples["valid"][-1])
        self.assertIn(samples["origin"][-2], {"high_alpha_disk", "low_alpha_disk", "bulge"})
        self.assertTrue(np.any(samples["origin"][:200] == "low_alpha_disk"))
        self.assertTrue(np.any(samples["origin"][:200] == "high_alpha_disk"))
        self.assertTrue(np.all((samples["Z"][:-1] >= .0001) & (samples["Z"][:-1] <= .06)))
        self.assertTrue(np.all(samples["birth_rate"][:-1] > 0.))
        self.assertTrue(np.all(samples["birth_rate_density"][:-1] > 0.))
        self.assertTrue(np.all(samples["metallicity_pdf"][:-1] > 0.))

    def test_explicit_Z_samples_radius_from_conditional_copula(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        ages = np.full(4_000, 3.5)
        metals = np.full(4_000, .01)
        samples = galaxy.generate_star(ages, metals, rng=23)
        self.assertTrue(samples["valid"].all())
        for code, sequence in enumerate(("low_alpha_disk", "high_alpha_disk")):
            rows = samples[samples["origin"] == sequence]
            self.assertGreater(len(rows), 0)
            key = 2 if code == 0 else 7
            marginal = galaxy._birth_sampler.disk_marginals[key]
            profile = galaxy._birth_sampler.disks[key].radial_profile
            mh = np.log10(.01 / SOLAR_Z)
            predicted = profile.ppf(marginal.sample_conditional_quantile(
                np.full(20_000, mh), np.random.default_rng(2), 20_000,
            ))
            self.assertAlmostEqual(rows["ini_rho"].mean(), predicted.mean(), delta=.3)
            self.assertAlmostEqual(rows["birth_rate_density"].mean(),
                                   rows["birth_rate_density"][0], delta=1e-8)

    def test_young_disk_births_follow_paper_gradient_and_scatter(self):
        galaxy = self.prepare(MilkyWay())
        samples = galaxy.generate_star(np.full(12_000, .5), rng=19)
        self.assertTrue(samples["valid"].all())
        self.assertTrue(np.all(samples["origin"] == "low_alpha_disk"))
        residual = np.log10(samples["Z"] / SOLAR_Z) + .074 * (samples["ini_rho"] - 8.)
        self.assertAlmostEqual(residual.mean(), 0., delta=.002)
        self.assertAlmostEqual(residual.std(), .05, delta=.002)

    def test_young_disk_conditioned_metallicity_uses_calibrated_radius(self):
        bounds = (.009, .0092)
        galaxy = MilkyWay(Z=bounds)
        galaxy.population_birth_windows()  # Exercise the pre-preparation mass query.
        self.prepare(galaxy)  # Reuse the expensive calibration in prepare_birth_sampler.
        galaxy.prepare_birth_sampler(**self.prepare_options)
        profile = galaxy._birth_sampler.disks[0].radial_profile
        radius = (profile.edges[1:] + profile.edges[:-1]) / 2.
        mean = -.074 * (radius - 8.)
        lo, hi = np.log10(np.array(bounds) / SOLAR_Z)
        mass = profile.probabilities * (ndtr((hi - mean) / .05) - ndtr((lo - mean) / .05))
        births, windows = galaxy.sample_population_births(60_000, rng=29)
        young_id = next(i for i, w in enumerate(windows) if w.tau_min == 0.)
        young = births[births["window"] == young_id]
        np.testing.assert_allclose(windows[young_id].metallicity_fraction, mass.sum(), rtol=1e-5)
        self.assertGreater(len(young), 100)
        self.assertTrue(np.all((young["Z"] >= bounds[0]) & (young["Z"] <= bounds[1])))
        self.assertAlmostEqual(young["ini_rho"].mean(), np.average(radius, weights=mass), delta=.15)

        Z = .0091
        samples = galaxy.generate_star(np.full(3_000, .5), Z, rng=31)
        self.assertTrue(samples["valid"].all())
        score = (np.log10(Z / SOLAR_Z) - mean) / .05
        mass = profile.probabilities * np.exp(-.5 * score**2)
        density = mass.sum() / (.05 * np.sqrt(2 * np.pi) * Z * np.log(10.))
        np.testing.assert_allclose(samples["birth_rate_density"], samples["birth_rate"] * density, rtol=1e-5)
        self.assertAlmostEqual(samples["ini_rho"].mean(), np.average(radius, weights=mass), delta=.1)

    def test_track_proposal_rate_weight_and_birth_coordinates(self):
        galaxy = self.prepare(MilkyWay())
        Z, q_Z = galaxy.sample_track_metallicities(100, rng=9)
        weighted = galaxy.generate_star(
            np.full(100, 8.5), Z, weight=2e-6, rng=43,
            metallicity_sampling_pdf=q_Z,
        )
        self.assertTrue(weighted["valid"].all())
        np.testing.assert_allclose(
            weighted["rate"], 2e-6 * weighted["birth_rate_density"] / q_Z,
        )
        self.assertTrue(np.all(weighted["ini_dist"] >= 0.))
        with self.assertRaisesRegex(ValueError, "proposal density"):
            galaxy.generate_star(8.5, Z[0], weight=1e-6, rng=43)

    def test_bulge_positions_and_velocities_obey_energy_cut(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        samples = galaxy.generate_star(np.full(500, 12.5), .006, rng=42)
        bulge = samples[samples["origin"] == "bulge"]
        self.assertGreater(len(bulge), 0)
        tracer = galaxy._birth_sampler.bulge.tracer
        kinetic = sum(bulge[axis]**2 for axis in ("ini_vR", "ini_vT", "ini_vz")) / 2
        available = tracer.raw_relative_potential(bulge["ini_rho"], bulge["ini_z"]) * tracer.sigma**2
        self.assertTrue(np.all(kinetic < available))
        self.assertTrue(np.all(bulge["ini_rho"] < tracer.cutoff_radius))

    def test_bulge_transfer_preserves_each_annular_mdf_and_age_window(self):
        from dataclasses import replace

        from popkin.galaxies.MW.birth_sampling import _sample_window_birth

        galaxy = self.prepare(MilkyWay())
        cohort = next(c for c in galaxy._birth_cohorts if len(c.output_windows) == 2)
        transfer = galaxy._birth_sampler.transfer
        untagged_cohort = replace(cohort, output_windows=(cohort.window,))
        size = 40_000
        Z, phase, tagged = _sample_window_birth(galaxy, cohort, size, np.random.default_rng(14), stratified=True)
        Z_before, phase_before, _ = _sample_window_birth(galaxy, untagged_cohort, size, np.random.default_rng(14))
        np.testing.assert_array_equal(Z, Z_before)
        np.testing.assert_array_equal(transfer.ring(phase[:, 0]), transfer.ring(phase_before[:, 0]))
        np.testing.assert_array_equal(phase[~tagged, 0], phase_before[~tagged, 0])
        self.assertAlmostEqual(tagged.mean(), .5, delta=.01)
        rings = transfer.ring(phase[tagged, 0])
        np.testing.assert_allclose(np.bincount(rings, minlength=len(transfer.take)) / len(rings),
                                   np.diff(transfer.bulge_q), atol=.007)
        births, windows = galaxy.sample_population_births(20_000, rng=3)
        old = {(w.origin, w.tau_min, w.tau_max) for w in windows
               if w.origin in ("high_alpha_disk", "bulge") and w.tau_min >= 11.}
        self.assertEqual(old, {("high_alpha_disk", 11., 12.), ("high_alpha_disk", 12., 13.), ("bulge", 12., 13.)})
        self.assertTrue(np.isfinite(births["ini_vz"]).all())

        narrow = self.prepare(MilkyWay(Z=(.002, .003)))
        births, windows = narrow.sample_population_births(40_000, rng=15)
        bulge_id = next(i for i, w in enumerate(windows) if w.origin == "bulge")
        expected = windows[bulge_id].formed_mass / sum(w.formed_mass for w in windows)
        self.assertAlmostEqual(np.mean(births["window"] == bulge_id), expected, delta=.002)

        no_bulge = self.prepare(MilkyWay(bulge_transfer_fraction=0.))
        ages = [11.5, 12., 12.5, 13.]
        reference = no_bulge.generate_star(ages, .006, rng=18)
        reassigned = galaxy.generate_star(ages, .006, rng=18)
        np.testing.assert_allclose(reassigned["birth_rate_density"], reference["birth_rate_density"])

    def test_pickle_and_cache_rebuild_remain_safe(self):
        galaxy = self.prepare(MilkyWay(Z=(.0001, .06)))
        restored = pickle.loads(pickle.dumps(galaxy))
        first = restored.generate_star(8.5, .01, rng=19)
        second = galaxy.generate_star(8.5, .01, rng=19)
        np.testing.assert_array_equal(first, second)
        old_disks = galaxy._birth_sampler.disks.copy()
        galaxy.prepare_birth_sampler(**self.prepare_options)
        self.assertTrue(all(galaxy._birth_sampler.disks[key] is disk for key, disk in old_disks.items()))

    def test_bulge_table_build_suppresses_galpy_origin_warning(self):
        self.assertEqual(self.origin_warnings, [])


if __name__ == "__main__":
    unittest.main()
