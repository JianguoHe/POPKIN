"""Physical constants and unit conversions."""


# Distance units.
km: float = 1e5                                # Kilometers to centimeters.
au: float = 1.49597870700e13                   # Astronomical units to centimeters.
au_R_sun: float = 215.029448208                # Astronomical units to solar radii.
pc: float = 3.08567758e18                      # Parsecs to centimeters.
kpc: float = 3.08567758e21                     # Kiloparsecs to centimeters.

# Time-unit conversions.
day_per_year: float = 365.25                   # Years to days.
sec_per_year: float = 3.15576e7                # Years to seconds.
sec_per_day: float = 86400                     # Days to seconds.

# Solar parameters.
M_sun: float = 1.9884e33                       # Solar mass (g).
R_sun: float = 6.957e10                        # Solar radius (cm).
L_sun: float = 3.83e33                         # Solar luminosity (erg/s).
Z_sun: float = 0.02                            # Solar metallicity.
T_eff_sun: float = 5780.0                      # Solar effective temperature (K).

# Physical constants.
G: float = 6.6743e-8                           # Gravitational constant (cm^3 g^-1 s^-2).
c_light: float = 2.99792458e10                 # Speed of light (cm/s).
m_p: float = 1.67262192595e-24                 # Proton mass (g).

# Kepler-law conversion constants.
period_to_sep: float = 215.029448208           # Orbital period (yr) to separation (R_sun).
sep_to_period: float = 0.00031714151           # Separation (R_sun) to orbital period (yr).



# Numeric tolerances.
tol = 1e-7
tiny = 1e-14


# Nuclear-burning efficiency constants.
ahe = 4
aco = 16
