# POPKIN architecture

The workspace selects a calculation. The drivers combine independent physics
models and arrange the output. A model can also be used directly from Python.

## Running a calculation

```text
run.py
    └── popkin.run(config, workspace=...)
        ├── runtime/logger.py         attach run-specific log handlers
        ├── runtime/report.py         run status, software, inputs and counts
        ├── drivers/_preflight.py     check requests and prepare population draws
        ├── config/stellar.py         bind physics and JIT before loading a kernel
        └── drivers/
            ├── sse.py, bse.py        individual tracks
            └── popsin.py, popbin.py
                ├── _population.py   batches and target catalogues
                ├── _environment.py  birth samples and track metadata
                ├── runtime/parallel.py   indexed worker tasks
                └── io/output_manager.py  writer processes and final merge
```

This is a call diagram. All module paths are relative to `src/popkin/`.
The public function in `drivers/workspace.py` resolves the output directory,
selects a driver by configuration type and returns the result path.
It leaves the working directory, Python search path and root logger unchanged.

### Two configuration lifetimes

- **Per run.** `config/controls_default.py` declares the keyword-only configurations.
  Each instance receives its own default mutable values. The run function
  resolves paths on a copy. Initial conditions, integration duration, step
  limits, grid settings, targets and output choices can vary between calls.
- **Per process.** `config/stellar.py` binds the program's `jit_enabled` flag
  and its `EvolutionConfig` together before the first kernel loads.
  `stars/_parameters.py` exposes the physical values to the compiled classes.
  `runtime/jit.py` uses the flag for decorators and population warm-up.
  Direct model imports bind default physics with JIT off.
  A later request for different physics or JIT raises an error before writing
  outputs. Start another interpreter for that calculation.

See [Configuring a run](configuration.md) for the public API and a parameter scan.

## Stellar evolution

`stars/single_star.py` keeps the fits and phase updates on `SingleStar`.
`StellarCal_H_star` computes the times and luminosities at the phase boundaries.
`StellarProp_H_star` then selects the phase from the effective age in Myr.
Stars above `M_FGB` skip the first giant branch. The HG and GB share the
envelope-loss decision. The two AGB phases share their core limits.
`StellarProp_core` applies the envelope correction after the phase update.

At fixed metallicity the hydrogen-rich track fits depend on `mass0`.
During an update, `_refresh_track` can reuse them when that mass is
unchanged. The nuclear limit `tn` is recalculated at the current mass and
phase. A switch to a helium or compact-object track invalidates the saved
fits. Calling `StellarCal()` explicitly always rebuilds the track.

At initialization, the stellar age is set to the requested phase entry
while the elapsed clock starts at zero. The HeGB entry is the first
crossing of the HeHG and HeGB radius fits during helium shell burning.
POPKIN rejects a requested giant phase if it is absent from the track.
The [configuration guide](configuration.md#starting-at-an-evolved-phase)
lists the codes and assumptions.

For hydrogen main-sequence stars, POPKIN uses Hurley, Pols & Tout (2000),
equations 5–7, with `zeta = log10(Z / 0.02)` and
`x = max(0.95, min(0.95 - 0.03 * (zeta + 0.30103), 0.99))`.
The main-sequence lifetime `t_ms` is the larger of `t_hook` and `x * t_BGB`.
The hook correction to luminosity and radius vanishes at `t_hook`. The
transition to the Hertzsprung gap occurs at `t_ms`. These times can differ
even for a star above `M_hook`. At or below that mass both hook amplitudes
are zero. The fitted times are recalculated when the effective mass changes.

The ordinary main-sequence step is 2% of the main-sequence lifetime.
For stars above `M_hook`, the solver shortens the step to reach
`0.99 * t_hook` and uses steps up to `0.001 * t_hook` through the end of
the hook. This resolves the brief radius peak that can trigger Roche-lobe
overflow while the donor is still on the main sequence. The step can
shrink further under the existing stellar and orbital limits.
The time step stored in `dt` is in years inside the solver and in Myr
in population catalogues.

The main-sequence radius fit can become nonpositive for very massive,
metal-poor merger products. POPKIN stops that track before taking the
logarithm and records an evolution failure. It does not impose a radius
floor or discard the excess mass. A finite extrapolation alone does
not establish the accuracy of a fit outside its calibration range.

### Hertzsprung gap and first giant branch

During ordinary HG evolution, POPKIN tries the current mass as the new effective initial
mass `mass0`, including after accretion and above `M_FGB`. The new track
must reach at least the existing core mass by the end of the HG (`GB[9]`).
An accepted track preserves the fraction of the HG already completed and
the core cannot shrink. Otherwise the star keeps its previous track and
age while retaining the actual mass change. The birth mass `mass_zams`
stays fixed. An HG star that absorbs a main-sequence companion into
its envelope during a CE merger keeps the original HG track (see below).

On the GB, low-mass stars follow the core mass–luminosity relation.
Above `M_HeF`, the core mass increases linearly from `GB[9]` to the He
ignition value `GB[10]`. If a merger requires a larger core than the
base of the GB can accommodate, POPKIN starts the product at He ignition
and inverts the He ignition fit directly.

For HG and GB stars, the thin-envelope correction uses the luminosity and
radius of the object that would remain after immediate stripping
(Hurley et al. 2000, section 6.3). POPKIN requires both `mass0 > M_HeF`
and an exposed mass above `zpars[10]` to form a helium main-sequence star.
This second threshold is the He ignition core mass at `M_HeF`. Otherwise
the limit is a zero-age helium white dwarf. At fixed core mass the
correction approaches the stripped object as the envelope disappears.
If the core grows across the threshold while a thin envelope remains,
the limiting object switches abruptly. The embedded core radius used for
spin and common-envelope calculations retains its separate prescription.

### Core helium burning

The CHeB lifetime `t_he()` is in Myr for all masses. The fractional age
`tau` runs from helium ignition to the base of the AGB. It sets the
core mass between `GB[10]` and `GB[11]` and the age of a newly exposed
helium star. Only the blue-loop interpolation uses the fraction of the
blue phase already completed.

| Effective initial mass | CHeB sequence |
| --- | --- |
| `mass0 <= M_HeF` | After the helium flash, restart on the zero-age horizontal branch at the current mass. |
| `M_HeF < mass0 <= M_FGB` | Contract along the giant branch to the luminosity minimum, then follow the blue loop. |
| `mass0 > M_FGB` | Start at the HG endpoint. After the blue phase, use the AGB radius fit. A zero blue fraction skips the loop. |

`blue_loop_fraction()` uses the Fortran SSE coefficients. The change in
the fit across `M_FGB` at higher metallicities is retained. The radius
interpolation follows Hurley et al. (2000), equations 64–65.

The usual CHeB step is 1% of the lifetime. When the initial contraction
or blue phase spans fewer than ten such steps, POPKIN limits each step
to one tenth of that interval and targets its endpoint. The existing
0.1-year minimum still applies. At the start of the contraction, the
solver estimates the radius change from the luminosity slope and
`dr_gb_dl` until the regular radius limiter has two CHeB samples.

### Asymptotic giant branch

On the early AGB (EAGB), the He core stays at its BAGB mass `GB[11]`
while the CO core grows inside it. At the first thermal pulse
(`tscls[13]`), second dredge-up reduces the He core to
`0.44 * GB[11] + 0.448` for BAGB core masses from 0.8 to below
2.25 solar masses. On the TPAGB the luminosity follows the shell
growth law before third dredge-up. Only a fraction `1 - lambda` of
the growth remains in the core. POPKIN inverts this same relation to
locate envelope exhaustion and the terminal age (Hurley et al. 2000,
section 5.4).

The AGB timestep and event checks share the terminal CO/ONe core mass
`GB[12]` and its age `tscls[14]`. POPKIN uses the following limits
before applying the SSE lower bound of 1.05 times the fitted CO core
mass at the BAGB (`GB[13]`).
All masses are in solar masses.

| BAGB He core | CO/ONe core limit | Event at the limit |
| --- | --- | --- |
| Below 1.83 | `chandrasekhar_mass` | Ia |
| From 1.83 to below 2.25 | `ecsn_core_mass_threshold` | ECSN |
| At least 2.25 | `0.773 * GB[11] - 0.35` | Core collapse or pair instability |

For the last row, POPKIN caps the terminal CO core at the fixed He
core mass. If a very massive, metal-poor track already exceeds this
bound at the BAGB, the track terminates there. This fallback prevents
a negative EAGB duration when the fits disagree.

Stripping the EAGB envelope exposes a helium giant. The embedded
core uses the original SSE interpolation timescale in
`_eagb_interpolation_end()` to preserve the radius used for spin and
common-envelope evolution. This timescale is independent of the event
clock. The embedded and stripped radii can differ. Losing the TPAGB envelope
below the terminal limit leaves a CO or ONe white dwarf. At equality,
the explosion takes precedence.

### Naked helium stars

The HeMS fits use `mass0` for luminosity and lifetime and the current
mass for radius. During helium shell burning, the smaller of the two
radii in Hurley et al. (2000), equations 85–88, selects HeHG or HeGB.
Both phases use the same shell growth law and keep `M_core` and
`M_co_core` equal. The original helium fits cover 0.32–10 solar masses
at `Z = 0.02`. Applying them at higher masses or other metallicities
involves extrapolation.

After EAGB stripping, POPKIN inverts the helium shell growth law at the
inherited CO core mass. If the inferred age would precede the end of
HeMS, POPKIN starts the shell at `t_ms` with the inherited core mass and
its corresponding luminosity. This POPKIN adjustment preserves the CO
core when the two fits disagree. Recomputing the track retains the
starting core until the star changes tracks. A merger that creates a new
helium giant instead solves for `mass0` at the HeMS endpoint.

Helium shell burning stops at the earlier of envelope exhaustion and
the appropriate explosion threshold. The available CO core follows
`min(mass, 1.45 * mass - 0.31)` in the fitted range. An existing core
can already exceed this value when the envelope is removed. For a
low-mass star that becomes a CO white dwarf, the unburned helium stays
on the star. The remnant's `mass` and `M_core` include this layer, while
`M_co_core` records the CO mass at formation. The catalogue still uses
the existing CO white dwarf type.

### Convective envelopes, spin and magnetic braking

`SingleStar.StellarProp_convective_envelope` uses the SSE `mrenv` fits
for the mass and depth of the outer convective layer and for the squared
gyration radius `k2`. The fits were calibrated at Z = 0.02. POPKIN uses
them at other metallicities with the corresponding stellar tracks.
Main-sequence stars retain the MS interpolation even where the extrapolated
base-of-giant-branch radius falls below the stellar radius. For naked
helium main-sequence stars the reference radius is the helium ZAMS radius.
POPKIN assumes a radiative exterior in this phase as in COMPAS and uses
the SSE HeMS fit `k2 = 0.08 - 0.03 * age / t_ms`. A helium shell-burning
star can develop a convective layer. Absent layers have zero mass and depth.

The moment of inertia in solar units is
`k2 * (mass - M_core) * R² + k3 * M_core * R_core²` (Hurley et al.
2000, eq. 109). The envelope term includes all mass outside the core.
The solver advances spin angular momentum with the previous torques,
then converts it to spin frequency using the new structure. It retains
the numerical floor of 1e-10 in spin angular momentum and the surface
Keplerian limit. Structural contraction and accretion can still cause
clipping. The model does not assign this excess to the orbit.

`spin_ratio` records `spin / critical_spin()` in [0, 1]. Massless
remnants have a value of zero. The critical rate is the Keplerian
angular frequency at the current physical radius. For an overflowing
donor, that radius may be smaller than the fitted radius saved in
`R`. The solver records the fraction at each step so rotation-dependent
accretion and the exported fraction use the same surface. For a compact
remnant this remains the evolution model's surface rotation proxy.
It is not the dimensionless Kerr spin of a black hole.

All three braking laws require a convective layer. Hydrogen main-sequence
braking also requires `0.35 < mass < 1.25` in solar masses. This mass
window does not apply to evolved donors. The Van prescription scales
the Rappaport torque by the squared ratio of the eddy turnover time to
2.8 million seconds. It shares the turnover calculation with convective
tides, using the depth available inside the physical stellar radius.
The convective tide efficiency is `min(1, (P_tid / (2 * tau_conv))²)`,
with unit efficiency at synchronization (Hurley et al. 2002, eqs. 31–33).

`magnetic_braking()` sets a torque. Once the phase step is known,
`timestep()` limits the spin loss from this torque alone to 3% of the
current spin angular momentum, then applies the mass, radius and wind
limits. Both binary components use the same procedure. The tidal
exchange is limited at synchronization and critical rotation before
checking the orbital angular momentum change. If the step shrinks,
the solver recomputes the exchange. The detached limit is 0.2% in
either direction. Semidetached systems retain the 2% net loss and
0.2% gravitational radiation limits.

### Stellar winds and first contact

Wind formulae return positive rates in solar masses per year.
`mdot_wind_loss` is negative and `mdot_wind_acc` is positive. The ordinary
step limits the net mass change to 1% and net loss to the remaining
envelope. The binary uses the shorter of the two stellar steps and
applies its orbital and transfer limits.

* `hurley2000` takes the strongest applicable rate and adds the
  luminous blue variable (LBV) contribution for hydrogen-rich stars.
* `belczynski2010` replaces other hydrogen-rich winds in the LBV regime.
  The Vink branches cover (12500, 25000] and (25000, 50000] K.
  The LBV switch requires both `L > 6e5` and `1e-5 R sqrt(L) > 1`
  in solar units. The previous physical radius follows from the saved
  luminosity and temperature because the track radius is the fitted
  mass-transfer radius.
* `merritt2026` uses the red-supergiant or Hurley prescription below
  8000 K for hydrogen-rich stars. At and above 8000 K, stars of at
  least 100 solar masses use Sabhahit winds only above the Eddington
  switch. The remaining hot stars use Vink–Sander winds. The rate and
  timestep share the two jump temperatures computed from the current
  luminosity, mass and metallicity. Equality belongs to the cooler
  branch at either jump. The additive LBV term depends on the cube
  of the excess above the radius–luminosity threshold, so the radius
  change target during LBV episodes is the smaller of 2% and
  `radial_change_fraction`.

For the two Vink models, the solver extrapolates the signed distance
to each active boundary using consecutive states in the same stellar
phase. For a moving boundary the distance is `Teff - T_jump(L, M, Z)`
evaluated separately at both times. When a crossing is predicted within
two candidate steps, the solver targets 90% of the estimated time to
the boundary. The prediction has a floor of 0.1 yr. Near a predicted
crossing and on the first step after a detected crossing, gross wind
loss is limited to 0.1% of stellar mass even when accretion offsets it.
This mass limit can require a shorter step.

An accreting OB star can repeatedly change wind regimes because the
net mass flux reverses across the jump. When two consecutive accreting
states are both within 0.1 K of the same OB boundary, the solver limits
the larger of the RLOF gain and the gross wind loss to one millionth
of the stellar mass per step. The rate still uses the instantaneous
temperature. The 8000 K and LBV switches retain their own predictors.

### Binary orbits, tides and eccentric contact

`BinaryStar` stores the semi-major axis in solar radii and the orbital
period in years. Inputs and saved periods are in days. The two Kepler
conversion factors are exact inverses to floating-point precision.
For a bound system, the solver advances orbital angular momentum and
eccentricity, then recovers the semi-major axis and updates the period,
orbital frequency and Roche-lobe radii together. A secular step limits
`abs(edot) * dt` to 2% of `1 - ecc` before the angular momentum check.
This controls the eccentricity contribution to the periastron distance.
During a compact inspiral, steps shorter than the clock resolution can
share a saved time. The clock carries their residual forward while the
orbit uses each physical step.

Convective tides use the full core-plus-envelope moment of inertia for
both the dimensionless gyration radius and the torque. For radiative
tides, the signed Sciarini torque can have three zeros in the model near
`ecc = 0.54`. The accessible equilibrium depends on the initial spin.
The limiter tests for a sign change along the proposed spin increment
and bisects only when a zero would be crossed. It also checks the
intervening extremum of the normalized torque so that a large step
cannot jump across two roots. Circular binaries use synchronous rotation
directly. This is a numerical treatment of the adopted eccentricity
expansion. Its high-eccentricity behavior is an extrapolation.

The Eggleton radii and saved `R1_div_RL1`, `R2_div_RL2` refer to the
semi-major axis. For each bound row the periastron filling factor is
`F = (R_mt / R_rl) / (1 - ecc)`. A detached star above 90% filling
has its own contact prediction based on the change in F per elapsed
year. Each row uses its own eccentricity. At contact the larger F
selects the donor. Simultaneous overflow and the existing instability
criteria still control the collision and common-envelope routes.

For stable transfer POPKIN evaluates the Hurley cubic prescription at
periastron, with zero flow at exact contact and a positive loss magnitude
proportional to `log(F)**3` for F above one. The donor rate is negative.
Using the periastron rate over a secular step is an approximation.
POPKIN does not integrate the transfer rate over orbital phase or
force immediate circularization. Contact prediction can still miss a
rapid reversal or a change during the first step in a new stellar phase.

### Stable mass transfer

`BinaryStar._stable_transfer` selects the stability criterion before
`RLOF` computes rates. For MS and HG donors and eligible massive CHeB
donors with an MS or HG companion, `mass_accretion_model` selects both
the stability fit in `stars/mt_stability.py` and the retention law.
The fit uses the birth masses in donor order and the initial period in
days. The rotation-dependent CHeB fallback below 12 solar masses at
birth uses the current mass ratio. Other channels retain their own
criteria, including the current donor-to-accretor mass ratio of at
most 0.628 for stable transfer between two white dwarfs.

For a positive supply rate, ordinary RLOF retains between zero and
the supplied rate, subject to the Eddington cap. POPKIN still uses
the accretor's initial hydrogen abundance in that cap. The orbital
torque plus both spin torques equals the signed rate of mass escaping
times its specific angular momentum. The default outflow carries the
accretor's specific orbital angular momentum. A supercritical CE-wind
uses `omega * (1.1 * sep)**2`. This balance applies to the transfer
rates. The later stellar spin update also enforces critical rotation.

The fitted hydrogen-burning interval on a WD includes both endpoints.
If the upper fit is below the lower fit at low mass, the wind models
fall back to `wd_nova_retention_fraction`. This is a modelling choice
outside a usable burning interval. The explicit CE option still forms
an envelope at or above the lower rate in this case. When a helium
star or WD forms an H-rich envelope, the formation step transfers a
common mass increment at the supplied rate, holding orbital and spin
angular momenta fixed. The nominal seed of 0.001 solar masses is
bounded by the donor envelope and the fractional mass step of either
component. During a subsequent CE merger, the remaining envelope
cannot exceed the initial one. A nonpositive inferred energy release
therefore gives zero ejected mass.

The first and subsequent semidetached steps limit net mass changes to
0.5% per star. For giant donors the solver also targets 10% of the
remaining envelope, with a 0.1 yr floor on this extra limit. An HG
donor following its current mass above `M_HeF` takes at most 0.5% of
the HG duration. Within one branch the solver inverts `mc_bgb` to
locate the last track that can contain the existing core. It avoids
extrapolating across `M_HeF` or `M_FGB`. During Eddington-limited
WD-to-WD transfer the limits on donor mass loss and GW angular
momentum loss tighten by a factor of four.

For a growing WD the solver lands on the applicable Chandrasekhar or
AIC mass using the net rate, including wind capture. Transfer from
types 7–10 also tests for He ignition at 0.7 solar masses for a He WD
or a net gain of 0.15 solar masses since formation for a CO WD.
The donor type at the start of the step determines the channel even
when the donor detaches or changes type at the end. The CO WD rule
uses net growth as a proxy and does not track the helium layer
composition across mixed accretion episodes.

### Common envelopes and mergers

`BinaryStar.CE_evolution` evaluates both stars before stripping either
one. In units with G = 1 it uses positive energy magnitudes

```text
B   = sum[ M (M - Mc) / (lambda R_mt) ]   over giant envelopes
Ei  = M1 M2 / (2 ai)
Ef  = Ei + B / ce_alpha
af  = m1 m2 / (2 Ef)
ef² = max(0, 1 - (1 - ei²) Ef / Ei)
```

Here `M` denotes the initial total mass of each star and `m` its
exposed mass. MS stars, HeMS stars and compact objects enter the
final orbit with their full masses. POPKIN keeps the full initial
masses and semi-major axis in `Ei`. The initial orbital term differs
from the core-mass convention in Hurley, Tout & Pols (2002), eq. 70.
The eccentricity rule compares `Ef` with the circularization energy
`Ei / (1 - ei²)`. This reference comes from circularization at fixed
masses and orbital angular momentum. During envelope loss it is a
model assumption and does not enforce conservation of orbital angular
momentum.

For each giant, `xl2010` interpolates between the fitted gravitational
and full binding parameters, then between metallicities. The
`wjl2016` tables already include internal energy. A track can cross
the same radius more than once, so the lookup retains the last
sample below the requested radius in evolutionary order between
the endpoints. Helium giants use `lambda = 0.5`.

Each embedded core and any unstripped companion must fit its
Eggleton lobe at `af (1 - ef)`. An HG donor also needs
`ce_allow_hg_survival`. For a surviving binary, the exposed stars
are re-evaluated and synchronized up to critical rotation. An exposed
helium star can expand beyond the embedded core radius. The next
interaction check then evaluates renewed overflow normally.

For a CE merger, contact fixes the periastron distance. POPKIN uses
the candidate residual eccentricity to estimate the corresponding
semi-major axis for the orbital energy. With retained envelope fraction
`f`, total mass `M`, merged core `Mc` and radius exponent `x`, the
dimensionless form of Hurley et al. (2002), eq. 77 is

```text
f [Mc/M + f (1 - Mc/M)]^(1+x) = B_remaining / B
```

The solver brackets `f` between zero and one. Both limits have explicit
solutions. The He giant plus hydrogen MS channel retains its separate
conservative prescription. An NS or BH inside a giant retains only
the compact object. Direct collisions and CE mergers use the progenitor
types and core masses before changing the product. The CHeB age
uses the processed helium contribution of each star (eqs. 82–83).

When an HG star absorbs a hydrogen MS star, the companion adds
envelope material only. The product keeps the giant's effective mass
and nuclear age throughout the remaining HG. Retrying a new track at
the combined mass on the first isolated step would artificially increase
the core mass. This exception is local to that merger channel.
The product carries forward the spin angular momentum of the star
holding the product, capped at break-up. A surviving NS or BH in a
giant or MS envelope keeps its own spin. POPKIN does not model how
the orbital angular momentum is partitioned between the product
and ejecta.

### Supernovae and compact remnants

At collapse, `M_core` holds the terminal CO mass. The pair-instability
test uses the BAGB helium-core proxy for an H-rich progenitor and the
remaining mass for a stripped helium star. For ordinary core collapse,
the helium mass available to the remnant model cannot exceed the mass
left at explosion. After formation, `M_core` holds the remnant mass.

Both Fryer engines use the same conversion from baryonic to gravitational
mass. Fallback is limited to the mass outside the proto-remnant. The
Maltsev model interpolates the CO thresholds using the first donor episode
and metallicity. Model A skips the random draw in its guaranteed NS window.
The Mandel mass model retains its two uniform draws in order, including
when the outcome is deterministic.

The kick prescription is independent of the remnant model. For a Mandel
kick, POPKIN uses the positive part of the difference between the CO and
remnant masses. This gives zero speed when the selected remnant is as
massive as the CO core or heavier. POPKIN retains its velocity scales of
520 km/s for neutron stars and 200 km/s for black holes. The speed
is sampled in [0, 2000) km/s. If the initial 100 normal draws all miss
the interval, the sampler tries up to 100 uniform proposals on that
interval, weighted by the same normal density.

For a lognormal cutoff more than two standard deviations below the mean
in log space, the sampler draws from the normal tail directly.
This changes the random sequence for those
cutoffs while preserving the truncated distribution.

The binary orbit uses `mass_pre_sn` from the explosion step, including
Ia events triggered during helium transfer. An ONe core undergoing ECSN
and an accreting ONe white dwarf undergoing AIC both form a 1.3 solar mass
NS with separate kick settings. When an accreting NS exceeds
`max_ns_mass`, the AIC row already records the black hole's radius and
luminosity.

### Orbital response to explosions

The stellar updates supply the two masses just before ejection and
the two remnant masses. `BinaryStar.update` first advances the secular
angular momentum and eccentricity to the event time, then reconstructs
the pre-explosion semi-major axis. An explosion during CE uses the
orbit already calculated by the CE solver. Neither path applies the
previous step's rates to the new orbit. After a bound impulse POPKIN
keeps the returned semi-major axis and eccentricity and reconstructs
the stored angular momentum with its binary Kepler conversion.

`stars/sn_binary.py` samples one mean anomaly per event. A fixed
`mean_anomaly` in radians can be supplied to `post_supernova_orbit`
for reproducible phase comparisons. In the local frame +x runs from
the companion to the exploding star, +y is prograde and +z is along
the pre-explosion orbital angular momentum. If both stars explode
at once, star 1 defines +x. Each kick is added to its own component
in this frame. A companion impact points along −x.

The sign of the post-impulse relative orbital energy distinguishes
bound orbits from escape. The eccentricity vector fixes the direction
of the outgoing asymptote even when the stars are initially approaching.
At zero energy within floating-point precision, the two asymptotic
velocities coincide. The standalone solver returns infinite semi-major
axis for this limit. Disrupted binary tracks retain their usual sentinel
values of zero separation and period and eccentricity −1.

Velocity columns are impulses in km/s relative to the barycentre just
before the event. The Galactic integrator applies each offset once,
including events on the first or last row.

| Field | Meaning |
| --- | --- |
| `v1_kick_*`, `v2_kick_*` | Natal kicks of the two remnants |
| `v_offset_*` | Recoil of a surviving binary, including asymmetric momentum from mass loss |
| `v1_offset_*`, `v2_offset_*` | Individual velocities at infinity after disruption, or the surviving companion's velocity after complete destruction of the other star. Later isolated explosions and prompt collapse of a merger product record their own kicks here. |

NaN marks an absent impulse. The two runaways share a single rotation
into the local Galactic velocity basis. Distinct events use separate
row-seeded rotations. The model does not transport the orbital plane
between explosions. The impulse calculation assumes point masses and
does not resolve hydrodynamic impacts during a close encounter.

### Disruption and the last saved row

After disruption, each survivor proposes its next step independently.
The binary advances both stars by the shorter step, clipped at the
next age-window boundary or endpoint. The last pending stellar update
is applied before saving the final row. An explosion at the endpoint
already recorded by the disruption handler keeps its original event
and velocity offsets. A run is complete only if the last saved time
matches the requested endpoint after the same unit conversion.

## Population synthesis

### From configuration to samples

1. `PopulationConfig` declares the birth model and validates the selected
   laws. POPSIN and POPBIN inherit those fields. Each concrete program
   supplies its own resolution, cuts and output selection.
2. `StellarPopulationModel(config)` constructs the IMF once. It computes
   the fractions of single and multiple systems and the formed mass per
   system. The driver passes its validated config directly to the model.
3. `model.binary` is a `BinarySampler` that uses the same config and IMF.
   It supplies the companion mean, companion selection probability and the
   [stepwise sampling methods](binary_initial_conditions.md#sampling-one-primary).
   Choose `sample_separations()` for Hurley and `sample_periods()` for
   Sana, Raghavan and POPKIN. Each system has a single orbital weight.
   There is no second set of binary scheme declarations.
4. The model's `create_single_star_parameter_space()` and
   `create_binary_star_parameter_space()` build complete catalogues of
   initial conditions. On a matching program config they inherit its
   bounds, seed, sampling method and grid resolution. Explicit method
   arguments take precedence. Both paths use a fresh generator for each
   full grid. The stepwise sampler advances its own stream across calls.

Within `population/`, `stellarpop.py` owns population fractions, the mass
budget and the reserved triple settings. `binary.py` exposes the stepwise
sampler. `distributions.py` groups the individual mass-ratio, orbital and
eccentricity laws. `popkin2026.py` holds the joint density and its
conditionals. `low_q.py` isolates the [experimental extension](low_q.md).
`sampling.py` integrates cells and `parameter_space.py` assembles grids.

### Grid probabilities

The primary IMF `phi(M)` integrates to one by number over its support.
The default `kroupa2001` uses the stellar slopes of Kroupa (2001),
Eq. 2, as a system-primary law. The two segments join continuously at
0.5 solar masses. The slopes above and below 1 solar mass coincide
within the upper segment. The `kroupa1993` and `weisz2015` models
have an additional break at 1 solar mass.
A custom support on `InitialMassFunction` changes the normalization.
The run's mass ranges only select a portion of that distribution.

At primary mass `M`, let `m0` be the minimum stellar mass. For a density
proportional to `q^(k-1)`, use `(k, q_min) = (1, 0)` for uniform mass
ratios and `(0.9, 0.1)` for Sana. The parent lower bound is
`r = max(m0/M, q_min)`. Intersect the requested q interval with
`[r, 1]` and the orbital support to get `[L, U]`. For analytic orbits,
the fraction passing the mass-ratio cut is
`C(M) = max(0, U^k - L^k) / (1 - r^k)`. At `M = m0` the only possible
companion has q = 1. POPKIN mass ratios use the corresponding integral
of the full joint density over all model periods.

For POPKIN periods the primary weight integrates the ratio law times
the conditional period acceptance over the selected q interval. The
conditional q and period weights within each parent then sum to one.
For analytic orbits the shared orbital grid carries the period or
semi-major axis cut. In both paths the primary weight also includes
the IMF and the binary fraction. See [the full calculation](binary_initial_conditions.md#integration-and-normalization).

The mean mass used to convert formed stellar mass into numbers of
systems covers the full IMF and, in the absence of triples, equals
`integral phi(M) [M + f_binary(M) E(M2|M)] dM`. With the parent floor `r`, the
analytic companion mean is `M k/(k+1) (1-r^(k+1))/(1-r^k)`, approaching `M` at
`r = 1`. It reduces to `(M + m0) / 2` for uniform mass ratios. The two
population drivers share this normalization. Selected grid weights
are applied once when computing rates and counts.

Eccentricity adds no weight factor. Four laws use only the shape
of the orbit array. The [Moe & Di Stefano fit](binary_initial_conditions.md#eccentricity)
uses primary mass and period. For Hurley orbits this step derives the
period from both masses and the sampled semi-major axis.

### Execution

1. Preflight checks columns, target expressions, required packages and the
   metallicity plan. It builds a weighted initial grid with
   `StellarPopulationModel`. The last column contains the initial probability
   weight. The parent process prepares environmental draws once with a
   separate random stream.
2. `drivers/_population.py` reuses these arrays across metallicities. The
   selected driver supplies its evolution function and JIT warm-up routine.
3. `PopulationBatch` holds the run settings, grid, birth arrays, metallicity,
   targets and queues. The worker initializer receives the task once. Each
   pool job passes a range of grid indices. Writers and workers use the same local
   `fork` context, leaving the host application's start method alone.
4. Each worker resolves a `TrackBirth`, evolves the system, checks its endpoint
   and evaluates target conditions. POPSIN accounts for destroyed stars and
   requested transients. POPBIN matches both component assignments and can
   compute gravitational-wave signal-to-noise ratios.
5. Matched tracks receive their metadata and optional orbit history.
   Simplified catalogues keep the initial state, type transitions, system
   and stellar events, and each target's own matches. Full catalogues keep complete tracks.
6. Each task returns a small `TrackResult` to the parent. The parent counts
   outcomes, looks up initial conditions for failures and writes the failure
   CSV. The stellar integration loop has no logging or coordination work.
7. Workers finish flushing their queues before writers stop. The output
   manager merges batches only after a successful pool and writer shutdown.
   The parent checks each target's merged row count against the sum reported
   by workers before publishing the catalogues for that metallicity.
   File row order can vary across parallel runs. Group by system index
   while preserving the order of rows within each track for comparisons.

### Environment contracts

| Environment | Birth information | Interpretation |
| --- | --- | --- |
| `None` | One fixed Z per grid pass | Separate catalogue for each configured Z |
| `cosmos` | Continuous birth Z and its proposal density | Reweight events in `Cosmos.event_rate` during analysis |
| `milky_way` | A single component, age window, birth Z and phase-space point per system | Forward steps in the assigned window contribute to present-day counts |

`population/metallicity.py` distinguishes the sampled `Z_birth` from the
clipped `Z` used for stellar fits. In the Galactic path,
`drivers/_galactic_births.py` handles the mass normalization and count
calculation. Age-window bounds are in Gyr, track times and `dt` in Myr,
and `rate` in inverse years. Thus `num = rate * dt * 1e6`.

## Parameter definitions and generated reference

A typed `parameter(...)` field on the owning class supplies the default,
description, unit, numerical limits or allowed names and optional example.
Declare named options as a mapping from each accepted value to
`Choice("Meaning in POPKIN", doi="…")`. The DOI is optional. The keys
provide the accepted values for validation, and the descriptions feed
the Python, terminal, Markdown and browser references.
Use `RunConfig` for all programs, `PopulationConfig` for both population
modes and `EvolutionConfig` for shared kernel settings. Put mode-specific
defaults on the corresponding concrete classes. Shared model tables and
column lists live in `model_defaults.py` and `output_defaults.py`.

`config/_fields.py` validates declared types and field constraints.
Keep relationships between multiple fields in the relevant class's
`__post_init__`. The underlying physical models validate detailed model
inputs. `config/reference.py` derives ownership and supported modes from
the same dataclass fields, grouping inherited fields and preserving
different definitions of the same name.

After changing a field, regenerate the [manual](parameters/index.md)
from the repository root in the editable POPKIN environment.

```bash
python -m scripts.generate_parameters
python -m scripts.generate_parameters --check
python -m pytest -q tests/drivers/test_parameters.py
```

The generator writes Markdown pages and a standalone HTML search page.
The regression suite checks their contents and constructs all documented
examples without starting a simulation.

## Where to make changes

| Change | Main implementation |
| --- | --- |
| Add a driver option | Declare the field once on its owning class in `config/controls_default.py` |
| Add a process-wide stellar prescription | Add it to `EvolutionConfig`, expose the scalar in `stars/_parameters.py` and import it in the kernel |
| Change an initial distribution or target filter | `population/` |
| Change the environment model | `galaxies/` or `cosmos/` |
| Connect an environment to population runs | `drivers/_environment.py`, the environment validation and the metallicity plan |
| Change a native stellar record or its labelled conversion | `tracks.py` |
| Add a catalogue format | `io/output_manager.py` |
| Change orbital or observational calculations | `kinematics/` or `observables/` |

Stellar coefficient tables and binding-energy prescriptions live in
`stars/metallicity/` and `stars/binding_energy/`. Population metallicity
sampling and stellar fit limits live in `population/metallicity.py`.

Run the [regression suite](../tests/README.md) from the repository root.
[Galaxy validation and figure scripts](../validation/galaxies/README.md)
have separate inputs and reproduction commands.
