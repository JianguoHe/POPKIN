"""Checks for continuous metallicity sampling and cosmological rate weights."""

import unittest

import numpy as np
from scipy.special import ndtr

from popkin.config.controls_default import metallicity_range_for_pop
from popkin.cosmos import Cosmos
from popkin.utils import population_metallicity_setup


class _UnitMassPopulation:
    @staticmethod
    def average_system_mass():
        return 1.0


class ContinuousCosmicMetallicityTests(unittest.TestCase):
    def setUp(self):
        self.cosmos = Cosmos()
        self.metallicity_range = metallicity_range_for_pop["cosmos"]

    def test_cosmos_defaults_to_continuous_metallicity(self):
        self.assertIsInstance(self.metallicity_range, tuple)
        plan = population_metallicity_setup("cosmos", metallicity_range_for_pop)
        self.assertEqual(plan.mode, "continuous")
        self.assertEqual(plan.bounds, self.metallicity_range)
        self.assertEqual(len(plan.batches), 1)
        self.assertEqual(plan.batches[0].mode, "continuous")
        self.assertEqual(plan.batches[0].bounds, self.metallicity_range)
        self.assertIsNone(plan.batches[0].value)
        for setting in (0.02, [0.01, 0.02], None):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                population_metallicity_setup("cosmos", {"cosmos": setting})

    def test_continuous_sampler_returns_positive_proposal_density(self):
        metallicity, proposal_pdf = self.cosmos.sample_metallicities(
            100_000, self.metallicity_range, rng=123,
        )
        self.assertTrue(np.all(np.isfinite(metallicity)))
        self.assertTrue(np.all(np.isfinite(proposal_pdf) & (proposal_pdf > 0)))
        self.assertTrue(np.all((metallicity >= self.metallicity_range[0])
                               & (metallicity <= self.metallicity_range[1])))

    def test_continuous_event_rate_uses_target_over_proposal_density(self):
        n_systems = 80_000
        metallicity, proposal_pdf = self.cosmos.sample_metallicities(
            n_systems, self.metallicity_range, rng=456,
        )
        events = np.empty(n_systems, dtype=[
            ("Z", "f8"), ("Z_birth", "f8"), ("metallicity_pdf", "f8"),
            ("weight", "f8"), ("delay_time", "f8"),
        ])
        events["Z"] = metallicity
        events["Z_birth"] = metallicity
        events["metallicity_pdf"] = proposal_pdf
        events["weight"] = 1.0 / n_systems
        events["delay_time"] = 0.0

        redshift = 1.0
        measured_fraction = np.mean(
            self.cosmos.metallicity_pdf(metallicity, redshift) / proposal_pdf,
        )
        center = self.cosmos.metallicity_log10_center(redshift)
        lo, hi = np.log10(np.asarray(self.metallicity_range) / self.cosmos.Z_sun)
        expected_fraction = ndtr((hi - center) / self.cosmos.sigma_dex) - ndtr(
            (lo - center) / self.cosmos.sigma_dex,
        )
        np.testing.assert_allclose(measured_fraction, expected_fraction, rtol=0.015)

        expected_rate = self.cosmos.sfr(redshift) * expected_fraction
        rate = self.cosmos.event_rate(
            redshift, events, None, _UnitMassPopulation(), include_delay=False,
        )
        np.testing.assert_allclose(rate, expected_rate, rtol=0.015)

    def test_continuous_delayed_rate_preserves_redshift_and_event_shapes(self):
        n_systems = 80_000
        metallicity, proposal_pdf = self.cosmos.sample_metallicities(
            n_systems, self.metallicity_range, rng=789,
        )
        events = np.empty(n_systems, dtype=[
            ("Z", "f8"), ("Z_birth", "f8"), ("metallicity_pdf", "f8"),
            ("weight", "f8"), ("delay_time", "f8"),
        ])
        events["Z"] = metallicity
        events["Z_birth"] = metallicity
        events["metallicity_pdf"] = proposal_pdf
        events["weight"] = 1.0 / n_systems
        events["delay_time"] = 500.0

        event_redshifts = np.array([0.5, 1.0])
        formation_redshifts = self.cosmos.formation_redshift(
            event_redshifts, np.full(event_redshifts.shape, 500.0),
        )
        log_z_min, log_z_max = np.log10(
            np.asarray(self.metallicity_range) / self.cosmos.Z_sun,
        )
        centers = self.cosmos.metallicity_log10_center(formation_redshifts)
        covered_fraction = ndtr(
            (log_z_max - centers) / self.cosmos.sigma_dex,
        ) - ndtr((log_z_min - centers) / self.cosmos.sigma_dex)
        expected = self.cosmos.sfr(formation_redshifts) * covered_fraction

        total = self.cosmos.event_rate(
            event_redshifts, events, None, _UnitMassPopulation(), include_delay=True,
        )
        np.testing.assert_allclose(total, expected, rtol=0.02)

        per_event = self.cosmos.event_rate(
            event_redshifts, events, None, _UnitMassPopulation(),
            include_delay=True, per_event=True,
        )
        self.assertEqual(per_event.shape, (n_systems, event_redshifts.size))
        np.testing.assert_allclose(per_event.sum(axis=0), total, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
