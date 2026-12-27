"""Model inputs used for normalization and calibrated environment defaults.

The public overrides are declared in controls_default.py. The model routines
merge partial overrides into these tables without changing the originals.
"""

# Metallicity configuration for population synthesis.
# milky_way: requires a (Z_min, Z_max) tuple for Galactic birth metallicities.
# cosmos: requires a tuple and continuously samples birth Z within its bounds.
# None: a scalar or list selects the discrete Z tracks to evolve.
# Omitting metallicity selects the default for the active environment.
metallicity_range_for_pop: dict[str | None, float | tuple[float, float] | list[float]] = {
    "milky_way": (0.0001, 0.06),
    "cosmos": (0.0001, 0.03),
    None: [0.01, 0.02, 0.03],
}

# Supported metallicity interval of the stellar-evolution fits used by all
# population-synthesis environments. Values outside this interval are clipped
# to the nearest boundary before POPSIN/POPBIN evolution.
population_evolution_Z_min: float = 0.0001
population_evolution_Z_max: float = 0.03

# The period window defines the extended Sana support. For Raghavan it
# selects a subset of the full Gaussian. Use sep_range for Hurley.

# Sana et al. (2012) slope, extended to the upper limit used by
# de Mink & Belczynski (2015), who used a slightly different slope.
# Minimum log10(P / day)
log10_P_min: float = 0.15

# Maximum log10(P / day)
log10_P_max: float = 5.5

# Power-law index for orbital period distribution in log space
log10_P_index: float = -0.55

# Raghavan et al. (2010) solar-type field companions, log10(P/day).
raghavan_log10_period_mean: float = 5.03
raghavan_log10_period_sigma: float = 2.28

# Full period support of the effective inner-binary model, log10(P/day).
popkin2026_log10_period_range: tuple[float, float] = (0.15, 8.0)

# Hurley2002 separation distribution
# Minimum orbital semi-major axis [unit: R_sun]
sep_min: float = 3.0

# Maximum orbital semi-major axis [unit: R_sun]
sep_max: float = 10000.0

# Catalogue windows when the corresponding POPBIN control is omitted.
default_log10_period_range = (log10_P_min, log10_P_max)
default_sep_range = (sep_min, sep_max)

# Adopted Milky Way age [unit: Gyr].
# The Milky Way birth model supports stellar ages from 0 to 13 Gyr.
# Changing this value alone does not update the model's age limits.
#
# Note:
#     Modification not recommended
MILKY_WAY_AGE: float = 13.0

# The disk grows and shifts from compact to extended over (growth_start_gyr, 0).
# The halo keeps its shape and grows in two stages, separated by halo_break_gyr.
# Before growth starts the potential is fixed. Times are lookback times in Gyr.
# The early disk/halo fractions are the milder-growth reference; the
# 0.20/0.40 comparison was motivated by Wagg et al. (2026), Appendix A.
# The compact Miyamoto–Nagai scale is a model choice motivated by inside-out growth.
milky_way_evolving_background_parameters: dict = {
    "growth_start_gyr": 12.0,
    "halo_break_gyr": 9.0,
    "disk_initial_mass_fraction": 0.45,
    "halo_initial_amplitude_fraction": 0.65,
    "halo_break_amplitude_fraction": 0.88,
    "compact_disk_scale_kpc": 1.95,
}

# Piecewise-constant disk SFRs in 1 Gyr lookback-time bins [Msun/yr].
# The disk rates are the adopted Imig et al. (2025) initial-mass histories,
# rebinned to 1 Gyr; the low-alpha 0-1 Gyr bin uses the Zasowski et al. (2025)
# recent-SFR extension. Their integrals are the formed (initial) stellar masses.
# For both sequences, formed mass assigned to ages >13 Gyr is spread
# uniformly over 11–13 Gyr before the bulge transfer.
# These rates set the formed-mass normalization independently of the revised
# within-window chemistry; they are not inferred from the normalized MDFs.
# These are formation rates, not present-day surviving stellar masses.
milky_way_sfh_edges_gyr: tuple[float, ...] = tuple(float(t) for t in range(14))
milky_way_disk_sfr_msun_per_year: dict[str, tuple[float, ...]] = {
    "low_alpha_disk": (
        1.9000000, 0.1212963, 0.6772725, 1.8130540, 2.5807780, 2.6693740,
        2.9672860, 2.9664050, 0.8620136, 0.8620136, 0.2285824, 0.2318311,
        0.1390470,
    ),
    "high_alpha_disk": (
        0.0, 0.0, 0.0, 0.1816850, 0.2946460, 0.9115793, 1.6430110,
        2.0633520, 3.5442750, 3.5442750, 6.6090810, 8.1559740, 5.8913210,
    ),
}

# Birth-radius ring edges [kpc] and target formed-mass fractions. The qDF
# supplies the calibrated shape within each ring; a truncated Gamma(k=2)
# supplies a preliminary profile before the catalogs are built. The targets
# use Ratcliffe et al. (2026) as a birth-radius prior. Low-alpha 0–1 Gyr
# uses Elia et al. (2022). Low-alpha 11–13 Gyr and high-alpha 3–5 Gyr
# borrow the adjacent profiles below. Their zero fractions are model inputs.
# Low-alpha 3–5 Gyr adjusts the prior to fit the present-day radius–MDF
# comparison; the base qDF scale length still comes from the prior.
# See Disk_Imig_Joint_Response_Results.md for the orbit-based checks.
milky_way_birth_radius_edges_kpc: tuple[float, ...] = (0., 2., 4., 6., 8., 10., 12., 25.)
milky_way_birth_radial_fractions: dict = {
    "low_alpha_disk": {
        (0., 1.): (0.0440859, 0.1082277, 0.3939392, 0.2618816, 0.1381724, 0.0340572, 0.0196361),
        (1., 3.): (0.0207514, 0.1048324, 0.1523201, 0.1495447, 0.1942837, 0.1945890, 0.1836787),
        (3., 5.): (0.1077387630, 0.3024410137, 0.1649051149, 0.1822473792, 0.1569953153, 0.0476874314, 0.0379849825),
        (5., 7.): (0.1946340, 0.2972335, 0.2397686, 0.1299284, 0.0717510, 0.0509789, 0.0157058),
        (7., 9.): (0.3146362, 0.3512166, 0.2160480, 0.0826005, 0.0260674, 0.0087304, 0.0007009),
        (9., 11.): (0.5971532, 0.3174811, 0.0793069, 0.0060588, 0., 0., 0.),
        (11., 13.): (0.5971532, 0.3174811, 0.0793069, 0.0060588, 0., 0., 0.),
    },
    "high_alpha_disk": {
        (3., 5.): (0., 0.1377135, 0.4442632, 0.2063088, 0.1603683, 0.0513463, 0.),
        (5., 7.): (0., 0.1377135, 0.4442632, 0.2063088, 0.1603683, 0.0513463, 0.),
        (7., 9.): (0.0755508, 0.3016411, 0.3240272, 0.1831314, 0.0944116, 0.0207028, 0.0005352),
        (9., 11.): (0.3127911, 0.3855770, 0.2179775, 0.0660770, 0.0157713, 0.0018061, 0.),
        (11., 13.): (0.4476750, 0.4167261, 0.1260492, 0.0095497, 0., 0., 0.),
    },
}

# Target birth [M/H] gradients in dex/kpc, by chemical sequence and qDF age window.
# For the youngest low-alpha window this is the slope of the analytic mean
# [M/H] at fixed R. In other windows the sampler fits the Gaussian copula
# to this slope using the actual radial CDF and MDF; the marginals stay fixed.
milky_way_birth_metallicity_gradients: dict = {
    "low_alpha_disk": {
        (0., 1.): -0.074,
        (1., 3.): -0.041,
        (3., 5.): -0.060,
        (5., 7.): -0.054,
        (7., 9.): -0.0352,
        (9., 11.): -0.01995,
        (11., 13.): -0.0183,
    },
    "high_alpha_disk": {
        (3., 5.): -0.02275,
        (5., 7.): -0.036,
        (7., 9.): -0.0396,
        (9., 11.): -0.009975,
        (11., 13.): -0.00915,
    },
}

# Milky Way birth phase-space model. Disk populations are named by their
# chemical sequences (low/high alpha), not by a geometric thin/thick split.
# Each age-window entry gives qDF parameters: hr, hsr, and hsz in kpc;
# sr and sz in km/s at the reference radius ro=8 kpc. hr is fitted to the
# starting birth-radius profile (Ratcliffe et al. 2026; Elia et al. 2022 for
# low-alpha 0-1 Gyr), before radial reweighting. The youngest low-alpha sr/sz are guided by Zhou et al.
# (2025). The older low-alpha and high-alpha sz values were selected against
# present-day disk heights in the evolving model (see the calibration notes).
# hsr and hsz remain independently configurable per age window;
# the fiducial model sets both to 10 kpc because their age trends are not
# constrained by the adopted birth-radius data.
milky_way_disk_qdf_parameters: dict = {
    "low_alpha_disk": {
        (0.0, 1.0): {"hr": 3.06, "sr": 7.0, "sz": 4.0, "hsr": 10.0, "hsz": 10.0},
        (1.0, 3.0): {"hr": 4.96, "sr": 9.1, "sz": 16.0, "hsr": 10.0, "hsz": 10.0},
        (3.0, 5.0): {"hr": 3.53, "sr": 13.4, "sz": 20.0, "hsr": 10.0, "hsz": 10.0},
        (5.0, 7.0): {"hr": 2.31, "sr": 17.7, "sz": 22.0, "hsr": 10.0, "hsz": 10.0},
        (7.0, 9.0): {"hr": 1.68, "sr": 22.0, "sz": 22.0, "hsr": 10.0, "hsz": 10.0},
        (9.0, 11.0): {"hr": 0.97, "sr": 22.0, "sz": 22.0, "hsr": 10.0, "hsz": 10.0},
        (11.0, 13.0): {"hr": 0.97, "sr": 22.0, "sz": 22.0, "hsr": 10.0, "hsz": 10.0},
    },
    "high_alpha_disk": {
        (3.0, 5.0): {"hr": 3.05, "sr": 36.0, "sz": 36.0, "hsr": 10.0, "hsz": 10.0},
        (5.0, 7.0): {"hr": 3.05, "sr": 36.0, "sz": 36.0, "hsr": 10.0, "hsz": 10.0},
        (7.0, 9.0): {"hr": 2.47, "sr": 36.0, "sz": 36.0, "hsr": 10.0, "hsz": 10.0},
        (9.0, 11.0): {"hr": 1.58, "sr": 36.0, "sz": 36.0, "hsr": 10.0, "hsz": 10.0},
        (11.0, 13.0): {"hr": 1.18, "sr": 36.0, "sz": 36.0, "hsr": 10.0, "hsz": 10.0},
    },
}

# Lowered-isothermal bulge birth model. sigma is in km/s; cutoff_radius is in kpc.
milky_way_bulge_parameters: dict = {"sigma": 100.0, "cutoff_radius": 5.0}

# Bar growth and thickening windows are (older, younger) lookback times in Gyr.
# Angle is measured from the Sun–centre line in galpy's positive phi direction.
# The thin-bar force ratio is max |F_phi| / |F_R,background| at z=0, 0.2–4 kpc.
milky_way_bar_parameters: dict = {
    "half_length_kpc": 5.0,
    "angle_deg": 28.0,
    "pattern_speed_kms_kpc": 39.0,
    "radial_softening_kpc": 0.50,
    "thin_softening_kpc": 0.18,
    "thick_softening_kpc": 0.50,
    "force_ratio": 0.20,
    "growth_gyr": (9.0, 8.0),
    "thickening_gyr": (8.0, 7.0),
}

# Each spiral episode is (peak lookback Gyr, pattern speed km/s/kpc, reference
# phase rad at t=0 and R=8 kpc). Width is the Gaussian standard deviation in
# Gyr. The force ratio is normalized at the peak in the midplane at 8 kpc.
milky_way_spiral_parameters: dict = {
    "arms": 4,
    "pitch_angle_deg": 15.0,
    "radial_scale_kpc": 7.0,
    "vertical_scale_kpc": 0.30,
    "width_gyr": 0.35,
    "force_ratio": 0.01,
    "episodes": ((7.5, 38.0, 0.25), (4.5, 30.0, 1.12), (1.5, 24.0, 2.10)),
}

# LEGWORK settings. Supply just the keys you want to override on POPBINConfig.
# Use "auto" for the detector default duration, arm length or confusion noise.
# Set confusion_noise to None to turn off the foreground.
# A custom instrument (instrument="custom") requires custom_psd.
gw_snr_parameters: dict = {
    "instrument": "LISA",
    "t_obs_yr": 4.0,
    "arm_length_m": 2.5e9,
    "confusion_noise": "robson19",
    "custom_psd": None,
    "approximate_R": False,
    "interpolate_g": False,
    "interpolate_sc": True,
}

# Additional POPBIN output columns, appended automatically when enabled:
#
# Column            Type       Unit                         Physical meaning
# gw_snr            float      --                           GW SNR using the initial distance (ini_dist)
# gw_snr_orbit      float      --                           GW SNR using the orbit-integrated distance (dist)
#
# gw_snr_orbit is added only when enable_orbital_integration=True.
# Include dist in info_orbit when using both orbit integration and GW SNR.
