"""Public POPKIN parameters, grouped by the configuration that declares them.

RunConfig fields go directly on SSEConfig, BSEConfig, POPSINConfig and POPBINConfig.
PopulationConfig adds fields shared by POPSINConfig and POPBINConfig.
EvolutionConfig fields go inside evolution=EvolutionConfig(...).
MilkyWayConfig fields go inside milky_way=MilkyWayConfig(...) for populations.
jit_enabled is set directly on the chosen program, independently of its physics.

Use popkin.describe("ccsn_remnant_prescription") to compare options.
Use popkin.describe("fryer2012_rapid") for a single value or popkin.search("wind") to browse.
The same fields drive construction, validation and docs/parameters/.
"""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import ClassVar
from math import isfinite, log

from . import model_defaults as model
from . import output_defaults as output
from ._fields import Choice, Options, configuration, parameter


@configuration
class EvolutionConfig(Options):
    """Stellar physics and numerical controls shared within one Python process."""

    # Numerical controls and initial spin
    compact_star_max_timestep: float = parameter(
        default=200.0, doc="Maximum time step for a white dwarf, neutron star or black hole.", unit="Myr", gt=0)
    radial_change_fraction: float = parameter(
        default=0.1, doc="Target fractional change in stellar radius per step.", gt=0)
    initial_spin_scheme: str = parameter(
        default="fitting", doc="Initial spin prescription. Synchronous rotation applies to binaries only.",
        choices={
            "fitting": Choice(
                "Estimate initial rotation from the stellar mass and radius using the main-sequence fit."),
            "spin-orbit-resonance": Choice(
                "Start both binary components spinning at the orbital angular frequency. Single stars keep "
                "the fitted spin."),
        })

    # Core collapse, fallback and natal kicks
    ccsn_remnant_prescription: str = parameter(
        default="maltsev2025",
        doc="Predict whether core collapse forms a neutron star or black hole and estimate its mass. "
        "Fallback is material that returns to the remnant after collapse. "
        "Both Fryer engines use the pre-collapse stellar mass and carbon–oxygen core mass to calculate "
        "fallback, then apply max_ns_mass to classify the remnant. For example, a 10 M_sun star "
        "at collapse with a 6.5 M_sun carbon–oxygen core gives a 9.00 M_sun black hole with the "
        "rapid fit and a 4.74 M_sun black hole with the delayed fit under the default mass limit. "
        "Set natal kicks separately with ccsn_kick_prescription.",
        choices={
            "fryer2012_rapid": Choice(
                "Fryer et al. (2012) rapid engine. The shock revives early after core bounce. "
                "POPKIN uses a fixed 1.0 M_sun proto-remnant. For carbon–oxygen core masses "
                "in [6, 7) M_sun or at least 11 M_sun, all material outside it falls back. "
                "This can leave a gap between neutron-star and black-hole masses.",
                doi="10.1088/0004-637X/749/1/91"),
            "fryer2012_delayed": Choice(
                "Fryer et al. (2012) delayed engine. A later explosion allows more accretion. The "
                "proto-remnant mass varies with carbon–oxygen core mass, and gradual fallback can populate "
                "the low-mass black-hole range.",
                doi="10.1088/0004-637X/749/1/91"),
            "mandel2020": Choice(
                "Mandel & Müller (2020). Sample neutron-star or black-hole formation and remnant mass "
                "probabilistically from the carbon–oxygen and helium core masses. Similar progenitors can "
                "leave different remnants.",
                doi="10.1093/mnras/staa3043"),
            "maltsev2025": Choice(
                "Maltsev et al. (2025). Metallicity and the first donor mass-transfer episode shift the "
                "carbon–oxygen core mass thresholds for neutron-star formation, fallback and direct "
                "collapse. See ccsn_remnant_maltsev_fallback_model.",
                doi="10.1051/0004-6361/202554931"),
        })
    ccsn_remnant_maltsev_fallback: float = parameter(
        default=0.5, doc="Fallback fraction for the fallback black-hole branch of the Maltsev model.", ge=0, le=1)
    ccsn_remnant_maltsev_fallback_model: str = parameter(
        default="B", doc="Fallback probability in the intermediate region of the maltsev2025 remnant model.",
        choices={
            "A": Choice(
                "Preserve the guaranteed neutron-star window. Elsewhere in the intermediate region the "
                "fallback branch has probability 15%."),
            "B": Choice(
                "Use a 10% probability of entering the fallback branch across the whole intermediate "
                "region."),
        })
    ccsn_kick_prescription: str = parameter(
        default="maxwellian", doc="Natal kick distribution for core-collapse supernovae.",
        choices={
            "zero": Choice("Apply no natal kick. Symmetric mass loss can still change a binary orbit."),
            "maxwellian": Choice(
                "Draw three independent Gaussian velocity components with dispersion "
                "ccsn_kick_maxwellian_sigma. The resulting speed is Maxwellian."),
            "lognormal": Choice(
                "Draw a lognormal speed and an isotropic direction. The mu and sigma parameters refer to "
                "the natural log of speed in km/s. A finite vmax rejects faster draws."),
            "mandel2020": Choice(
                "Mandel & Müller (2020). Draw a truncated normal speed whose mean depends on the "
                "carbon–oxygen core mass, remnant mass and remnant type. POPKIN sets the kick to zero "
                "when the remnant mass reaches or exceeds the CO core mass. This choice bypasses "
                "ccsn_kick_bh_scaling.",
                doi="10.1093/mnras/staa3043"),
        })
    ccsn_kick_maxwellian_sigma: float = parameter(
        default=217.0, doc="One-dimensional Maxwellian kick dispersion for core collapse (Disberg & Mandel 2025).",
        unit="km/s", ge=0)
    ccsn_kick_lognormal_mu: float = parameter(
        default=5.60, doc="Mean natural logarithm of the core-collapse kick speed expressed in km/s.")
    ccsn_kick_lognormal_sigma: float = parameter(
        default=0.68, doc="Standard deviation of the natural logarithm of core-collapse kick speed.", ge=0)
    ccsn_kick_lognormal_vmax: float | None = parameter(
        default=1000.0, doc="Upper cutoff for lognormal kicks. None disables truncation. With zero dispersion, "
        "the cutoff must allow the fixed speed exp(mu).", unit="km/s", gt=0)
    ccsn_kick_bh_scaling: str = parameter(
        default="fallback", doc="Black-hole kick scaling. The mandel2020 kick model uses its own scaling.",
        choices={
            "full": Choice("Keep the black hole’s full sampled kick velocity."),
            "zero": Choice("Set the black-hole kick to zero, leaving neutron-star kicks unchanged."),
            "fallback": Choice(
                "Multiply the sampled velocity by one minus the fallback fraction. Complete fallback gives "
                "zero kick."),
        })
    ecsn_kick_maxwellian_sigma: float = parameter(
        default=30.0, doc="One-dimensional kick dispersion for electron-capture supernovae.", unit="km/s", ge=0)
    aic_kick_maxwellian_sigma: float = parameter(
        default=30.0, doc="One-dimensional kick dispersion for accretion-induced collapse.", unit="km/s", ge=0)

    # Winds
    wind_model: str = parameter(
        default="merritt2026", doc="Stellar wind mass-loss prescription.",
        choices={
            "hurley2000": Choice(
                "Hurley et al. (2000). Use the strongest applicable wind rate and add the luminous blue "
                "variable contribution for hydrogen-rich stars."),
            "belczynski2010": Choice(
                "Belczynski et al. (2010). Apply separate helium-star and luminous blue variable winds, "
                "use Vink rates for OB stars and fall back to the Hurley rates elsewhere."),
            "merritt2026": Choice(
                "Merritt et al. (2026). Select separate rates for stripped helium stars, very massive "
                "stars, hot OB stars and red supergiants. Use Hurley rates outside these regimes."),
        }, example="hurley2000")
    reimers_eta: float = parameter(default=0.5, doc="Reimers wind mass-loss coefficient.", ge=0)
    reimers_tidal_enhancement: float = parameter(
        default=0.0, doc="Tidal enhancement of the Reimers wind.", ge=0)
    wr_hamann_wind_factor: float = parameter(
        default=1.0, doc="Hamann Wolf-Rayet wind scale factor.", ge=0, le=1)
    lbv_belczynski_wind_factor: float = parameter(
        default=1.5, doc="Belczynski luminous blue variable wind scale factor.", ge=0)
    wind_bhl_factor: float = parameter(
        default=1.5, doc="Bondi-Hoyle wind accretion factor.", ge=0, binary_only=True)
    wind_velocity_scale: float = parameter(
        default=0.125, doc="Scale factor for squared wind speed in wind accretion.", gt=0, binary_only=True)
    wind_angular_momentum_efficiency: float = parameter(
        default=1.0, doc="Specific angular momentum transfer efficiency in wind accretion.", binary_only=True)

    # Magnetic braking
    magnetic_braking_prescription: str = parameter(
        default="hurley2002",
        doc="Magnetic braking removes spin angular momentum from stars with a convective envelope. "
            "On the hydrogen main sequence it applies only for 0.35 < M/M_sun < 1.25. "
            "Helium main-sequence stars and compact remnants have no magnetic braking.",
        choices={
            "rappaport1983": Choice(
                "Rappaport et al. (1983). Spin loss scales as the cube of spin frequency and a power of "
                "radius set by magnetic_braking_radius_exponent."),
            "hurley2002": Choice(
                "Hurley et al. (2002). Scale the torque by the convective-envelope mass fraction and the "
                "cube of radius times spin frequency."),
            "van2019": Choice(
                "Van et al. (2019). Multiply the Rappaport torque by the squared ratio of stellar to solar "
                "convective turnover time."),
        })
    magnetic_braking_radius_exponent: float = parameter(
        default=4.0, doc="Radius exponent in the Rappaport torque used by rappaport1983 and van2019.")

    # mass transfer
    mass_accretion_model: str = parameter(
        default="rotation dependent",
        doc="Mass retention for accretors of types 0, 1, 2 and 4. Also selects the Shao & Li (2014) "
            "stability fit for MS, HG and eligible massive CHeB donors with an MS or HG companion.",
        choices={
            "rotation dependent": Choice(
                "Reduce the retained fraction as the accretor spins up. At critical rotation it retains no "
                "transferred mass.",
                doi="10.1088/0004-637X/796/1/37"),
            "half accretion": Choice("Retain half of the mass transferred by the donor."),
            "thermal equilibrium": Choice(
                "Limit retention to the smaller of unity and ten times the ratio of the mass-transfer "
                "timescale to the accretor’s thermal timescale."),
        }, binary_only=True)
    wd_supercritical_accretion_model: str = parameter(
        default="CE-wind", doc="Treatment of hydrogen-rich transfer above the white dwarf burning limit. "
            "When the fitted upper rate falls below the lower one, both wind models use "
            "wd_nova_retention_fraction. CE still allows an envelope at or above the lower rate.",
        choices={
            "CE-wind": Choice(
                "Cap accretion at the critical burning rate. Excess mass leaves in a common-envelope wind "
                "carrying the specific angular momentum at 1.1 times the orbital separation (Cui et al. "
                "2022).",
                doi="10.1051/0004-6361/202141335"),
            "CE": Choice(
                "Allow a hydrogen-rich envelope to form around the white dwarf and follow the "
                "common-envelope branch."),
            "OTW": Choice(
                "Cap accretion at the critical burning rate. An optically thick wind removes excess mass "
                "with the accretor’s specific orbital angular momentum."),
        }, binary_only=True)
    max_wd_mass_stable_mt_to_ns_bh: float = parameter(
        default=1.25, doc="Maximum white dwarf mass for stable transfer to a neutron star or black hole.",
        unit="M_sun", gt=0, binary_only=True)
    wd_nova_retention_fraction: float = parameter(
        default=0.001, doc="Fraction retained by a white dwarf after nova outbursts. Also used by CE-wind "
            "and OTW where the fitted stable hydrogen-burning interval disappears.", ge=0, le=1, binary_only=True)
    mass_transfer_eddington_factor: float = parameter(
        default=1.0, doc="Multiplier of the Eddington limit on retained mass during stable transfer. "
            "The rate uses the accretor radius and its initial hydrogen mass fraction.", ge=0, binary_only=True)

    # Common envelope
    ce_alpha: float = parameter(
        default=1.0, doc="Efficiency of converting released orbital energy into envelope ejection. "
        "A larger value generally leaves a wider orbit. Both giant envelopes contribute to the energy cost.",
        example=0.8, binary_only=True)
    ce_lambda_prescription: str = parameter(
        default="xl2010", doc="Envelope binding parameter for hydrogen-rich donors. Helium stars use a fixed value of 0.5.",
        choices={
            "xl2010": Choice(
                "Xu & Li (2010). Use stage-dependent fits and mix gravitational and internal-energy "
                "contributions with ce_internal_energy_fraction.",
                doi="10.1088/0004-637X/716/1/114"),
            "wjl2016": Choice(
                "Wang et al. (2016). Read tabulated binding parameters for the star’s mass and radius and "
                "interpolate in metallicity. Use the tabulated lambda including internal energy for "
                "Z >= 0.0001, with the Z = 0.02 table above solar metallicity.",
                doi="10.1088/1674-4527/16/8/126"),
        }, binary_only=True)
    ce_internal_energy_fraction: float = parameter(
        default=1.0, doc="For xl2010 only, interpolate lambda between gravitational binding alone (0) "
        "and the fit including internal energy (1).",
        ge=0, le=1, binary_only=True)
    ce_allow_hg_survival: bool = parameter(
        default=True, doc="Allow a hydrogen-rich Hertzsprung-gap donor to survive if the exposed components "
        "fit their Roche lobes at periastron. False forces a merger for these donors.", binary_only=True)

    # Compact objects
    chandrasekhar_mass: float = parameter(
        default=1.44, doc="Chandrasekhar mass for white dwarfs.", unit="M_sun", gt=0)
    ecsn_core_mass_threshold: float = parameter(
        default=1.38, doc="ONe core mass threshold for electron-capture collapse.", unit="M_sun", gt=0)
    max_ns_mass: float = parameter(default=2.5, doc="Maximum neutron star mass.", unit="M_sun", gt=0)
    wd_use_modified_mestel_cooling: bool = parameter(
        default=False, doc="Use modified Mestel white dwarf cooling.")

    def __post_init__(self):
        super().__post_init__()
        vmax = self.ccsn_kick_lognormal_vmax
        if (self.ccsn_kick_prescription == "lognormal" and self.ccsn_kick_lognormal_sigma == 0.
                and vmax is not None and self.ccsn_kick_lognormal_mu > log(vmax)):
            raise ValueError("With zero dispersion, ccsn_kick_lognormal_vmax must allow exp(ccsn_kick_lognormal_mu)")


@configuration
class RunConfig(Options):
    """Top-level settings shared by all four run modes."""

    program: ClassVar[str]
    data_dir: Path | str | None = parameter(
        default=None, doc="Output directory relative to the workspace, or an absolute path. "
        "None selects the program directory under data/.", example="results")
    evolution: EvolutionConfig = parameter(
        default_factory=EvolutionConfig,
        doc="Stellar physics and numerical controls. Use EvolutionConfig(...).")
    max_evolution_time: float = parameter(
        default=13000.0, doc="Maximum duration of a track. Galactic runs must cover the oldest selected birth window.",
        unit="Myr", gt=0)
    max_evolution_steps: int = parameter(
        default=20000, doc="Maximum number of saved steps and capacity of the evolution arrays.", ge=1)
    output_precision: int = parameter(default=6, doc="Significant digits in CSV output.", ge=1)


_INITIAL_TYPE_HELP = (
    "0 or 1 starts on the hydrogen MS (subtype by mass), 2 HG, 3 GB, 4 CHeB, 5 EAGB, "
    "6 TPAGB, 7 HeMS, 8 HeHG, 9 HeGB, 10 HeWD, 11 COWD, 12 ONeWD, 13 NS, 14 BH. "
    "Giant phases start at phase entry on the input-mass track, with no prior wind loss. "
    "A phase absent from that track raises an error."
)


@configuration
class SSEConfig(RunConfig):
    """Single-star evolution."""

    program: ClassVar[str] = "sse"
    jit_enabled: bool = parameter(
        default=False, doc="Compile stellar evolution with Numba. Leave off to avoid compilation for one star.")
    mass: float = parameter(default=1.0, doc="Initial stellar mass.", unit="M_sun", gt=0, example=10.0)
    metallicity: float = parameter(
        default=0.02, doc="Initial metal mass fraction of the single star.", gt=0, lt=1)
    star_type: int = parameter(default=1, doc="Initial stellar type. " + _INITIAL_TYPE_HELP, ge=0, le=14)
    index: int = parameter(default=10, doc="Random seed for this single-star track.", ge=0)
    output_columns: list[str] = parameter(
        default=output.sse_output_columns, doc="Columns written to star.csv.", example=["time", "type", "mass"])


@configuration
class BSEConfig(RunConfig):
    """Binary evolution. Set exactly one of period or sep."""

    program: ClassVar[str] = "bse"
    jit_enabled: bool = parameter(
        default=False, doc="Compile stellar evolution with Numba. Leave off to avoid compilation for one binary.")
    m1: float = parameter(default=10.0, doc="Initial primary mass.", unit="M_sun", gt=0)
    m2: float = parameter(default=5.0, doc="Initial secondary mass.", unit="M_sun", gt=0)
    metallicity: float = parameter(
        default=0.02, doc="Initial metal mass fraction of both stars.", gt=0, lt=1)
    period: float | None = parameter(
        default=None, doc="Initial orbital period. Supply either period or sep.", unit="days", gt=0, example=1000.0)
    sep: float | None = parameter(
        default=None, doc="Initial semi-major axis. Supply either period or sep.", unit="R_sun", gt=0, example=100.0)
    ecc: float = parameter(default=0.0, doc="Initial orbital eccentricity.", ge=0, lt=1)
    type1: int = parameter(default=1, doc="Initial primary type. " + _INITIAL_TYPE_HELP, ge=0, le=14)
    type2: int = parameter(default=1, doc="Initial secondary type. " + _INITIAL_TYPE_HELP, ge=0, le=14)
    index: int = parameter(default=10, doc="Random seed for this binary track.", ge=0)
    output_columns: list[str] = parameter(
        default=output.bse_output_columns, doc="Columns written to binary.csv.", example=["time", "m1", "m2"])
    star_output_columns: list[str] = parameter(
        default=output.sse_output_columns, doc="Columns for star1.csv and star2.csv.", example=["time", "mass"])

    def __post_init__(self):
        super().__post_init__()
        if (self.period is None) == (self.sep is None):
            raise ValueError("Set exactly one of period or sep")



@configuration
class MilkyWayConfig(Options):
    """Milky Way birth, chemistry and orbital model settings.

    The SFR table supplies one rate per configured Gyr. Birth-radius fractions
    correspond to the fixed model annuli. Supply only the sequences and windows
    to replace. Radial fractions must sum to one in every supplied window.
    """
    disk_star_formation_rate: dict[str, tuple[float, ...]] = parameter(
        default=model.milky_way_disk_sfr_msun_per_year,
        doc="Initial stellar mass-formation rates for low_alpha_disk and high_alpha_disk, "
        "in Msun/year. Each replacement sequence is a complete 13-bin table aligned to the "
        "fixed SFH age edges from 0 to 13 Gyr. Other sequences keep their defaults.",
        unit="M_sun/yr", baseline=model.milky_way_disk_sfr_msun_per_year,
        example={"low_alpha_disk": model.milky_way_disk_sfr_msun_per_year["low_alpha_disk"]})
    birth_radial_fractions: dict = parameter(
        default=model.milky_way_birth_radial_fractions,
        doc="Formed-mass fractions in the fixed seven radial annuli [0, 2, 4, 6, 8, 10, 12, 25] kpc, "
        "by disk sequence and age-window tuple. Each supplied window must contain seven non-negative "
        "fractions that sum to one. Unspecified sequences and windows keep their defaults.",
        baseline=model.milky_way_birth_radial_fractions,
        example={"low_alpha_disk": {(0.0, 1.0): model.milky_way_birth_radial_fractions[
            "low_alpha_disk"][(0.0, 1.0)]}})
    disk_qdf_parameters: dict = parameter(
        default=model.milky_way_disk_qdf_parameters,
        doc="Calibrated disk qDF parameters by sequence and age window. Length scales use kpc; "
        "velocity scales use km/s. Supply partial dictionaries to override hr, sr, sz, hsr or hsz. "
        "Unspecified values keep the displayed defaults.",
        baseline=model.milky_way_disk_qdf_parameters,
        example={"low_alpha_disk": {(0.0, 1.0): {"sr": 7.0}}})
    birth_metallicity_gradients: dict = parameter(
        default=model.milky_way_birth_metallicity_gradients,
        doc="Target birth [M/H] slopes in dex/kpc by disk sequence and age window. Supply selected "
        "windows to override. Unspecified sequences and windows keep the displayed defaults.",
        unit="dex/kpc", baseline=model.milky_way_birth_metallicity_gradients,
        example={"high_alpha_disk": {(3.0, 5.0): -0.030}})
    bulge_transfer_fraction: float = parameter(
        default=0.5, doc="Share of the 12-13 Gyr high-alpha formed mass moved to the central bulge tracer. "
        "Every tracer annulus must be supplied by the parent disk.", ge=0, le=1)
    bulge_parameters: dict = parameter(
        default=model.milky_way_bulge_parameters,
        doc="Lowered-isothermal bulge velocity dispersion in km/s and cutoff radius in kpc.",
        baseline=model.milky_way_bulge_parameters, example={"sigma": 100.0})

    enable_evolving_background: bool = parameter(
        default=False, doc="Use historical axisymmetric birth snapshots and, when integrating orbits, "
        "a growing disk and halo.", example=True)
    evolving_background_parameters: dict = parameter(
        default=model.milky_way_evolving_background_parameters,
        doc="Historical potential growth times, scale lengths and relative mass amplitudes.",
        baseline=model.milky_way_evolving_background_parameters,
        context={"enable_evolving_background": True}, example={"disk_initial_mass_fraction": 0.45})
    enable_bar: bool = parameter(
        default=False, doc="Include a rotating bar during orbit integration.", example=True,
        context={"enable_orbital_integration": True})
    enable_spiral: bool = parameter(
        default=False, doc="Include transient spiral arms during orbit integration.", example=True,
        context={"enable_orbital_integration": True})
    bar_parameters: dict = parameter(
        default=model.milky_way_bar_parameters, doc="Bar geometry, force, rotation and growth history.",
        baseline=model.milky_way_bar_parameters,
        context={"enable_orbital_integration": True, "enable_bar": True}, example={"force_ratio": 0.2})
    spiral_parameters: dict = parameter(
        default=model.milky_way_spiral_parameters,
        doc="Spiral arm geometry, episode timing, rotation and force.",
        baseline=model.milky_way_spiral_parameters,
        context={"enable_orbital_integration": True, "enable_spiral": True}, example={"force_ratio": 0.01})
    enable_orbital_integration: bool = parameter(
        default=False, doc="Integrate Galactic orbits for matched population rows.", example=True)
    galactic_columns: list[str] = parameter(
        default=output.galactic_columns,
        doc="Milky Way birth metadata fields appended to each population catalogue.",
        example=["origin", "tau_min", "tau_max"])
    enable_smbh: bool = parameter(
        default=False, doc="Include Sgr A* in the Galactic potential.", example=True,
        context={"enable_orbital_integration": True})
    orbit_columns: dict = parameter(
        default=output.info_orbit, doc="Requested orbit fields by coordinate or velocity group.",
        context={"enable_orbital_integration": True},
        example={"Galactocentric": ["rho", "z"]})

    def __post_init__(self):
        super().__post_init__()
        for name, baseline in (
            ("birth_radial_fractions", model.milky_way_birth_radial_fractions),
            ("birth_metallicity_gradients", model.milky_way_birth_metallicity_gradients),
        ):
            object.__setattr__(self, name, _merge_mw_table(name, baseline, getattr(self, name)))
        object.__setattr__(
            self, "disk_star_formation_rate",
            _merge_mw_table(
                "disk_star_formation_rate", model.milky_way_disk_sfr_msun_per_year,
                self.disk_star_formation_rate, replace_sequence=True,
            ),
        )
        object.__setattr__(
            self, "disk_qdf_parameters",
            _merge_mw_table(
                "disk_qdf_parameters", model.milky_way_disk_qdf_parameters,
                self.disk_qdf_parameters, merge_window_mappings=True,
            ),
        )
        for name, baseline in (
            ("bulge_parameters", model.milky_way_bulge_parameters),
            ("evolving_background_parameters", model.milky_way_evolving_background_parameters),
            ("bar_parameters", model.milky_way_bar_parameters),
            ("spiral_parameters", model.milky_way_spiral_parameters),
        ):
            object.__setattr__(self, name, _merge_mw_mapping(name, baseline, getattr(self, name)))
        for sequence, rates in self.disk_star_formation_rate.items():
            if len(rates) != len(model.milky_way_sfh_edges_gyr) - 1 or any(
                    not isinstance(x, (int, float)) or isinstance(x, bool) or not isfinite(x) or x < 0
                    for x in rates):
                raise ValueError(f"{sequence} SFR must contain 13 finite non-negative rates in Msun/year")
        for sequence, windows in self.birth_radial_fractions.items():
            for epoch, fractions in windows.items():
                if (len(fractions) != len(model.milky_way_birth_radius_edges_kpc) - 1
                        or any(not isinstance(x, (int, float)) or isinstance(x, bool)
                               or not isfinite(x) or x < 0 for x in fractions)
                        or abs(sum(fractions) - 1.0) > 1e-6):
                    raise ValueError(f"{sequence} radial fractions in {epoch} need seven non-negative "
                                     "values summing to one")
        if self.enable_bar and not self.enable_orbital_integration:
            raise ValueError("enable_bar requires enable_orbital_integration=True")
        if self.enable_spiral and not self.enable_orbital_integration:
            raise ValueError("enable_spiral requires enable_orbital_integration=True")


def _merge_mw_mapping(name, baseline, overrides):
    """Fill a parameter dictionary without losing unspecified calibrated values."""
    if not isinstance(overrides, dict):
        raise TypeError(f"{name} must be a dictionary")
    unknown = overrides.keys() - baseline.keys()
    if unknown:
        raise ValueError(f"{name} has unknown keys {unknown!r}. Available keys: {list(baseline)}")
    return {**baseline, **overrides}


def _merge_mw_table(name, baseline, overrides, *, replace_sequence=False, merge_window_mappings=False):
    """Merge Galactic table overrides while preserving every unspecified default.

    Most tables replace selected age-window values. SFR replaces a whole
    sequence, while qDF overrides merge selected keys within each age window.
    """
    if not isinstance(overrides, dict):
        raise TypeError(f"{name} must be a dictionary")
    unknown = overrides.keys() - baseline.keys()
    if unknown:
        raise ValueError(f"{name} has unknown sequences {unknown!r}. Available: {list(baseline)}")
    merged = deepcopy(baseline)
    for sequence, replacements in overrides.items():
        if replace_sequence:
            if isinstance(replacements, dict):
                raise TypeError(f"{name}[{sequence!r}] must replace the complete sequence value")
            merged[sequence] = tuple(replacements)
            continue
        if not isinstance(replacements, dict):
            raise TypeError(f"{name}[{sequence!r}] must map age windows to values")
        unknown_windows = replacements.keys() - merged[sequence].keys()
        if unknown_windows:
            raise ValueError(f"{name}[{sequence!r}] has unknown age windows {unknown_windows!r}")
        if merge_window_mappings:
            for window, values in replacements.items():
                if not isinstance(values, dict):
                    raise TypeError(f"{name}[{sequence!r}][{window!r}] must be a dictionary")
                merged[sequence][window] = {**merged[sequence][window], **values}
        else:
            merged[sequence].update(replacements)
    return merged


@configuration
class PopulationConfig(RunConfig):
    """Top-level options shared by both population synthesis modes."""

    # Birth model shared by POPSIN and POPBIN.
    imf_scheme: str = parameter(
        default="kroupa2001", doc="Number-normalized mass distribution of single stars and binary primaries. "
        "Keep m_range or m1_range within its support. A narrower selection retains its full-population weight.",
        choices={
            "kroupa2001": Choice(
                "Kroupa (2001), Eq. 2. Use dN/dM proportional to M^−1.3 below 0.5 M_sun "
                "and M^−2.3 above it. POPKIN normalizes the stellar part over 0.08–150 M_sun.",
                doi="10.1046/j.1365-8711.2001.04022.x"),
            "kroupa1993": Choice(
                "Kroupa, Tout & Gilmore (1993) slopes −1.3, −2.2, −2.7 at breaks of 0.5 and 1 M_sun. "
                "Set m_range or m1_range within 0.1–100 M_sun."),
            "weisz2015": Choice(
                "Weisz et al. (2015) measured a high-mass slope in young M31 clusters above 2 M_sun. "
                "POPKIN uses −1.3, −2.3 and −2.45 in dN/dM with breaks at 0.5 and 1 M_sun. "
                "Set m_range or m1_range within 0.08–100 M_sun."),
        })
    binary_fraction: str | float | Callable = parameter(
        default="offner2023", doc="Fraction of systems with companions at each primary mass. Also accepts a "
        "constant in [0, 1] or a function of scalar and array masses. The grid integrates this fraction with the IMF.",
        choices={
            "offner2023": Choice(
                "POPKIN sigmoid fit to nine multiplicity fractions in Offner et al. (2023), Table 1. "
                "Count each multiple, including triples, as one effective binary. The fit extrapolates "
                "above 50 M_sun and does not measure the close-binary fraction."),
            "haaften2013": Choice(
                "Van Haaften et al. (2013), Eq. A.2. Use 0.5 + 0.25 log10(M1/M_sun) on "
                "0.08–100 M_sun. POPKIN holds the fraction at one above 100 M_sun."),
        }, ge=0, le=1)
    binary_mass_ratio_scheme: str = parameter(
        default="uniform", doc="Birth distribution of q = M2/M1. Use the same setting in POPSIN and POPBIN "
        "to convert formed stellar mass to a common number of systems.",
        choices={
            "uniform": Choice(
                "Constant density from the IMF minimum divided by M1 to 1. This is uniform in M2 at fixed M1."),
            "sana2012": Choice(
                "Galactic O-star fit, p(q) proportional to q^−0.1 from 0.1 to 1. POPKIN also requires "
                "M2 at least the IMF minimum. Applying this law to other primaries is an extrapolation.",
                doi="10.1126/science.1223344"),
            "popkin2026": Choice(
                "Mass-ratio marginal of the POPKIN joint model over its full period range. "
                "The native law uses q >= 0.1 and the IMF mass floor. Combine low-mass fits from Offner et al. (2023) "
                "with Moe & Di Stefano (2017) across 0.6–0.8 M_sun. Freeze the latter above 40 M_sun. "
                "Use the same orbit model to recover the joint distribution.",
                doi="10.3847/1538-4365/aa6fb6"),
        })
    binary_orbit_scheme: str = parameter(
        default="sana2012", doc="POPBIN orbit model. POPSIN accepts this setting without using it. "
        "Use log10_period_range for periods or sep_range for separation. If only the other "
        "range is supplied, POPBIN reports it and uses the model default without converting the cut. "
        "The popkin2026 law conditions the period on both masses. Other laws share one orbital grid.",
        choices={
            "sana2012": Choice(
                "POPKIN extends the Galactic O-star period law p(x) proportional to x^−0.55, "
                "x = log10(P/day), from x = 0.15–3.5 to 0.15–5.5. Longer periods and other "
                "primary masses are extrapolations.", doi="10.1126/science.1223344"),
            "raghavan2010": Choice(
                "Solar-type field comparison (F6–K3, roughly 0.75–1.25 M_sun). The observed pairs "
                "include orbits in higher multiples. Applying the fit at birth or to other masses "
                "requires extra assumptions. The default window 0.15–5.5 contains 56.55% of the "
                "full normal distribution in log10(P/day) with mean 5.03 and dispersion 2.28.",
                doi="10.1088/0067-0049/190/1/1"),
            "hurley2002": Choice(
                "Hurley et al. (2002). Use a uniform density in log separation on 3–10000 R_sun. "
                "Set sep_range in solar radii."),
            "popkin2026": Choice(
                "Conditional period at fixed M1 and q from the POPKIN joint model, log10(P/day) "
                "from 0.15 to 8.0 with a mass-dependent inner-pair limit. Native mode requires q >= 0.1. "
                "Set binary_low_q_scheme to survey to add a separate low-q period law.",
                doi="10.3847/1538-4365/aa6fb6"),
        })
    binary_ecc_scheme: str = parameter(
        default="zero", doc="POPBIN eccentricities. Draw one per binary without extra weight. "
        "Only moe2017 depends on mass and period. POPSIN ignores this setting.",
        choices={
            "zero": Choice("Start all binaries on circular orbits (e = 0)."),
            "uniform": Choice(
                "Choose equally among ten discrete eccentricities from 0.0 through 0.9 in steps of 0.1."),
            "thermal": Choice("Draw continuously with density p(e) = 2e for 0 ≤ e < 1."),
            "sana2012": Choice(
                "O-star marginal distribution p(e) proportional to e^−0.42 on 0–0.9, independent of period. "
                "Short-period pairs may start in contact.", doi="10.1126/science.1223344"),
            "moe2017": Choice(
                "Moe & Di Stefano (2017) fit given primary mass and period. Circular at short periods. "
                "The density tapers to zero above 80% of the eccentricity ceiling. Extrapolate the late-type "
                "fit below 0.8 M_sun. For Hurley orbits compute the period from both masses and separation.",
                doi="10.3847/1538-4365/aa6fb6"),
        })

    binary_low_q_scheme: str = parameter(
        default="native", doc="Treatment of stellar companions below q = 0.1. Use the same choice "
        "in POPSIN and POPBIN. The grid selection q_range is applied afterwards.",
        choices={
            "native": Choice("Use each law on its original support. Sana and POPKIN ratios start at 0.1."),
            "survey": Choice(
                "Experimental extension for sana2012 and popkin2026 down to the stellar mass floor. "
                "Use a flat low-q branch with a separate frequency informed by A/F and B-star surveys. "
                "With offner2023 preserve the high-q fraction above 1.6 M_sun and total multiplicity below "
                "1.25 M_sun. Other binary fractions retain their specified total. Uniform q stays uniform. "
                "POPKIN periods use a separate low-q fit. Other orbital laws retain their own periods. "
                "Above 16 M_sun the prescription is an extrapolation. See docs/low_q.md."),
        })

    # Environment and sampling controls.
    environment: str | None = parameter(
        default="milky_way", doc="Formation environment and interpretation of population weights.",
        choices={
            None: Choice(
                "Evolve the full grid once per fixed metallicity. Supply a scalar Z or a list. Outputs "
                "have a Z suffix."),
            "milky_way": Choice(
                "Sample Galactic birth ages, metallicities and phase space. Compute present-day counts and "
                "optionally integrate orbits."),
            "cosmos": Choice(
                "Sample continuous birth metallicities and save their proposal densities for cosmic "
                "event-rate calculations."),
        })
    metallicity: float | tuple[float, float] | list[float] | None = parameter(
        default=None, doc="Birth metal mass fraction. Use a scalar or list with environment=None and a continuous "
        "(Z_min, Z_max) interval for Galactic or cosmic births. None uses the environment defaults.",
        example=(0.002, 0.003), baseline=model.metallicity_range_for_pop)
    parallel: int = parameter(default=4, doc="Number of worker processes for population synthesis.", ge=1)
    sampling_method: str = parameter(
        default="jitter", doc="Choose the representative point of each cell. Weights integrate the selected "
        "system distribution over each cell, including any mass-ratio cut.",
        choices={
            "jitter": Choice(
                "Draw from the model distribution conditional on each logarithmic cell. "
                "Set sampling_seed for repeatable draws."),
            "grid": Choice(
                "Use fixed logarithmic coordinates. With more than one point, include both endpoints "
                "of the feasible interval. Skip cells with zero probability."),
        })
    sampling_seed: int | None = parameter(
        default=1,
        doc="Random seed for grid placement, eccentricities and environment draws. None gives fresh draws.", ge=0)
    simplify_output: bool = parameter(
        default=True,
        doc="Keep the first row, type changes, events and target matches. False retains full selected tracks.")
    output_format: str = parameter(
        default="parquet", doc="Catalogue file format.",
        choices={
            "parquet": Choice(
                "Write a compressed, column-oriented Parquet dataset directory. Read it as a single table."),
            "csv": Choice("Write a comma-separated text file. output_precision controls the significant digits."),
            "hdf5": Choice("Write an HDF5 table under the key data. Read it with pandas.read_hdf."),
            "npy": Choice(
                "Write a NumPy structured array. Load it with numpy.load to preserve field names and "
                "numerical types."),
        })

    milky_way: MilkyWayConfig = parameter(
        default_factory=MilkyWayConfig,
        doc="Milky Way birth and orbit settings. Use MilkyWayConfig(...).", example=MilkyWayConfig())

    @property
    def uses_separation(self):
        """Whether the native orbital coordinate is semi-major axis in solar radii."""
        return self.binary_orbit_scheme == "hurley2002"

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.milky_way, MilkyWayConfig):
            raise TypeError("milky_way must be a MilkyWayConfig")
        if self.environment != "milky_way" and self.milky_way.enable_orbital_integration:
            raise ValueError("Galactic orbit integration requires environment='milky_way'")


@configuration
class POPSINConfig(PopulationConfig):
    """Single-star population with an IMF-weighted mass grid."""

    program: ClassVar[str] = "popsin"
    jit_enabled: bool = parameter(
        default=True, doc="Compile single-star evolution with Numba before starting workers. "
        "Set False for a quick test on a small grid.")
    n_grid: int = parameter(
        default=10000, doc="Number of initial single-star mass grid cells.", ge=1, example=100)
    m_range: tuple[float, float] = parameter(
        default=(0.1, 150.0), doc="Initial single-star mass interval.", unit="M_sun")
    targets: list[dict] = parameter(
        default=output.target_popsin,
        doc="Single-star selection dictionaries with a filename, optional star filter and events.",
        example=[{"filename": "BH", "star": "type == 'BH'"}])
    output_columns: list[str] = parameter(
        default=output.popsin_output_columns, doc="Base catalogue fields for each single star.",
        example=["index", "time", "type", "mass", "weight", "dt", "Z"])


@configuration
class POPBINConfig(PopulationConfig):
    """Binary population with conditional secondary masses and an orbital grid."""

    program: ClassVar[str] = "popbin"
    jit_enabled: bool = parameter(
        default=True, doc="Compile binary evolution with Numba before starting workers. "
        "Set False for a quick test on a small grid.")

    # Grid resolution and catalogue selection windows.
    n_grid: int = parameter(
        default=50, doc="Cells per primary and orbital axis, and maximum companion cells per primary. "
        "The experimental survey extension grids each side of q = 0.1 separately.",
        ge=1, example=5)
    m1_range: tuple[float, float] = parameter(
        default=(0.1, 150.0), doc="Initial primary mass interval.", unit="M_sun")
    q_range: tuple[float, float] = parameter(
        default=(0.0, 1.0), doc="Initial mass ratio q = M2/M1. Require 0 <= lower < upper <= 1. "
        "Intersect with the minimum stellar mass and model limits. With native low-q settings, Sana and POPKIN "
        "mass ratios and POPKIN periods start at q = 0.1. Retain the selected probability.",
        example=(0.2, 0.8))
    log10_period_range: tuple[float, float] | None = parameter(
        default=None, doc=f"None uses {model.default_log10_period_range} for sana2012 and raghavan2010 "
        f"or {model.popkin2026_log10_period_range} for popkin2026. A narrower window retains the selected "
        "probability. Ignored by hurley2002.",
        unit="log10(P/day)", example=model.default_log10_period_range)
    sep_range: tuple[float, float] | None = parameter(
        default=None, doc=f"Semi-major axis window for hurley2002. None uses {model.default_sep_range}. "
        "Ignored by period models.",
        unit="R_sun", example=model.default_sep_range, context={"binary_orbit_scheme": "hurley2002"})

    targets: list[dict] = parameter(
        default=output.target_popbin,
        doc="Binary selections with a filename and optional star1, star2, binary and events filters. "
        "Both component assignments are considered.", example=[{"filename": "BH", "star1": "type == 'BH'"}])
    output_columns: dict[str, list[str]] = parameter(
        default=output.popbin_output_columns, doc="Binary catalogue fields and optional star1 and star2 fields.",
        example={"binary": ["index", "time", "m1", "m2", "weight"], "star1": ["R"]})
    enable_gw_snr: bool = parameter(
        default=False, doc="Calculate gravitational-wave SNR for compact binaries in the Milky Way.", example=True)
    gw_snr_parameters: dict = parameter(
        default={}, doc="LEGWORK detector settings. Duration is in years and arm length in metres.",
        baseline=model.gw_snr_parameters, context={"enable_gw_snr": True}, example={"t_obs_yr": 6.0})

    def orbit_window(self):
        """Return the active field, inactive field and effective bounds in config units."""
        if self.uses_separation:
            return "sep_range", "log10_period_range", self.sep_range or model.default_sep_range
        default = (model.popkin2026_log10_period_range if self.binary_orbit_scheme == "popkin2026"
                   else model.default_log10_period_range)
        return "log10_period_range", "sep_range", self.log10_period_range or default

    def __post_init__(self):
        super().__post_init__()
        if not 0. <= self.q_range[0] < self.q_range[1] <= 1.:
            raise ValueError("q_range must satisfy 0 <= lower < upper <= 1")
        if self.enable_gw_snr and self.environment != "milky_way":
            raise ValueError("GW SNR requires environment='milky_way'")
