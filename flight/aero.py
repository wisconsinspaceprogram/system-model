"""
Vehicle drag coefficient vs Mach and altitude (port of the legacy
Main_Flight_Calculator.py models).

"mjolnir": empirical sea-level Cd(M) fit plus an altitude increment, from
    KTH thesis (kth.diva-portal.org/smash/get/diva2:1881325/FULLTEXT01.pdf).
"mjolnir_extended": the sea-level fit with a hypersonic rise above M 5, and the
    altitude increment scaled by (rho/rho_0)^0.5. This is the model the legacy
    flight calculator used for every analysis.

The altitude-increment fit takes altitude in km (callers pass metres; it is
converted here). The extended model caps it at 10 km. Note the legacy
calculator passed metres straight in with a cap of 10, so its altitude term
saturated 10 m above the pad; results here differ from it slightly because of
this fix.
"""

import math

from flight.atmosphere import air_conditions

_RHO_SL = air_conditions(0.0)[2]


def cd_sea_level(M):
    k1, k2, k3, k4, k5, k6, k7, k8 = 0.657, -0.151, 0.00979, 0.440, -0.164, 0.0740, 72.1, 0.985
    x = -k7 * (M - k8)
    if x > 700.0:                       # exp overflow guard: logistic -> subsonic branch
        return k4 + k5 * M + k6 * M * M
    e = math.exp(x)
    return ((k1 + k2 * M + k3 * M * M) + (k4 + k5 * M + k6 * M * M) * e) / (1.0 + e)


ALT_FIT_CAP_KM = 10.0


def cd_altitude_increment(h, M):
    """Cd increment at altitude h [m] (the fit itself is in km)."""
    c1, c2, c3 = 8.54e-5, 1.96e-3, -0.357
    z = h / 1000.0
    return z * (c1 * z + c2) * max(M, 1e-4) ** c3


def cd_mjolnir(h, M):
    return cd_sea_level(M) + cd_altitude_increment(h, M)


def cd_mjolnir_extended(h, M, rho=None):
    cd = cd_sea_level(M)
    if M > 5.0:
        cd *= 1.0 + 0.4 * (1.0 - math.exp(-0.4 * (M - 5.0)))
    rho = air_conditions(h)[2] if rho is None else rho
    return cd + cd_altitude_increment(min(h, ALT_FIT_CAP_KM * 1000.0), M) * (rho / _RHO_SL) ** 0.5


DRAG_MODELS = {
    "mjolnir_extended": cd_mjolnir_extended,
    "mjolnir": lambda h, M, rho=None: cd_mjolnir(h, M),
    "none": lambda h, M, rho=None: 0.0,
}


def drag_model(name):
    try:
        return DRAG_MODELS[name]
    except KeyError:
        raise ValueError(f"unknown drag model {name!r}; choose from {sorted(DRAG_MODELS)}") from None
