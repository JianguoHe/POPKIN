# Experimental stellar companions below q = 0.1

Keep `binary_low_q_scheme="native"` for the published model ranges.
For a sensitivity run with either `sana2012` or `popkin2026` mass ratios,
use the same settings in both population programs.

```python
from popkin import POPBINConfig, POPSINConfig

birth = dict(binary_mass_ratio_scheme="popkin2026", binary_orbit_scheme="popkin2026",
             binary_ecc_scheme="moe2017", binary_low_q_scheme="survey")
singles = POPSINConfig(**birth)
pairs = POPBINConfig(**birth, q_range=(0., 1.))
```

Use `q_range=(0., 0.1)` for the low branch alone. In full catalogues
each side of 0.1 gets a separate grid, which can increase track counts.
Use weights to count systems. This option is provisional, especially
for O stars and q below 0.06. It has no effect on the uniform ratio
density. It supplies missing low-q periods when paired with the
POPKIN orbit law. Other orbit choices keep their own laws.

## Accounting

The prototype assigns one effective pair per multiple. When a system
contains both high- and low-q companions, the high-q branch takes
precedence. Low-only systems have a flat density in linear q from
the stellar floor m0/M to 0.1. Their amplitude is estimated separately.
For the fitted Offner et al. (2023) Table 1 fraction F, set

```text
L = (1 − F) [1 − exp(−rate × max(0, 0.1 − m0/M))]
H = F − (1 − blend) L
binary = H + L
single = 1 − H − L
```

The blend rises linearly in log mass from 0 to 1 across 1.25–1.6
solar masses. This retains total multiplicity for FGKM and the high-q
fraction for OBA (Offner et al. §2.1). User-supplied fractions and the
Haaften law keep their total and use L/(H+L) as the low share.
Both programs apply the resulting mean companion mass before grid cuts.

## Provisional fit and checks

[Calibration script](../validation/population/calibrate_low_q.py) and
[implementation](../src/popkin/population/low_q.py). The coefficients
describe a trial birth population. The catalogue has no uniform selection
function across all separations. Quoted ranges omit systematic uncertainty.

- Gratton et al. (2023), VizieR J/A+A/678/A93, Tables E.1, E.3 and E.4.
  Of 181 targets, one lacks E.4 and two lack a usable first companion
  mass. Using a 0.08 solar mass minimum, 109 of 178 have at least one
  high-q companion, 22 have only low-q detections and 47 have no measured
  stellar companion. Fourteen of the 22 rely on dynamical mass estimates.
  A conditional fit to those 69 systems without a high-q detection yields
  a rate of 7.24 above 3.5 solar masses. Removing the 14 candidates gives
  2.74. Neither fit corrects for undetected companions.
- Murphy et al. (2018), §§5.2.2–5.2.4. Match the 7.2 ratio of the 0.10–0.25
  and lower bins for the clean 100–1500 day sample using the POPKIN joint
  model with Moe eccentricities and an approximate primary mass distribution.
  This gives 0.605 below 2.3 solar masses. Interpolate the rates in log mass.
- POPKIN low-q periods use a broad normal in log10 days (3.40, 2.00)
  fitted to 19 catalogue estimates above ten days. For q ≥ 0.06 the model
  adds a trial close component (0.70, 0.23). Its weight rises in log mass
  from zero at 2.3 to 0.576 at 5 solar masses. Both components use the
  existing inner-period support. The close weight matches 0.77% for
  q = 0.06–0.10 and 3–8.5 days in Moe & Di Stefano (2015), Table 5,
  approximating the LMC selection by 6–16 solar masses with Kroupa weights.
  The shape and its extrapolation to other environments remain uncertain.
- Adjacent bins for the joint model give 0.56% and 0.88% against 0.73 ± 0.26%
  and 0.51 ± 0.21%. At 17–50 solar masses the model gives only 1.08% in
  q = 0.05–0.10 among q ≥ 0.05 for 1.41–1000 days. Integrating the central
  O-star power law from Shenar et al. (2022, arXiv:2207.07674) gives 3.66%.
  This is a comparison with an inferred shape across a different survey.
  The O-star extrapolation should not be used as a precision rate estimate.

To reproduce the provisional fit from the public catalogue, run from the
repository root with POPKIN installed.

```sh
curl -L --fail 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/678/A93&-out.all&-out.max=500' -o /tmp/popkin-gratton.tsv
python validation/population/calibrate_low_q.py --catalogue /tmp/popkin-gratton.tsv
```
