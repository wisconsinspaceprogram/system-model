"""
International Standard Atmosphere (port of the legacy Main_Flight_Calculator.py model).

Layered ISA to 84.852 km (standard base heights and lapse rates); above that an
isothermal exponential extension. Geopotential altitude, constant g0.
"""

import math

G0 = 9.80665
R_AIR = 287.05          # [J/kg-K]
GAMMA_AIR = 1.4
P_SL = 101325.0         # [Pa]
T_SL = 288.15           # [K]

_BASES = (0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0)
_LAPSE = (-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020)


def _layer_top(T, P, L, dh):
    if L == 0.0:
        return T, P * math.exp(-G0 * dh / (R_AIR * T))
    T2 = T + L * dh
    return T2, P * (T2 / T) ** (-G0 / (L * R_AIR))


# base conditions of every layer, precomputed
_BASE_STATE = [(0.0, T_SL, P_SL)]
for _i, _L in enumerate(_LAPSE):
    _h0, _T0, _P0 = _BASE_STATE[-1]
    _T1, _P1 = _layer_top(_T0, _P0, _L, _BASES[_i + 1] - _h0)
    _BASE_STATE.append((_BASES[_i + 1], _T1, _P1))


def air_conditions(h):
    """(T [K], p [Pa], rho [kg/m^3], a [m/s]) at altitude h [m] (clamped at 0)."""
    h = max(h, 0.0)
    for i, L in enumerate(_LAPSE):
        if h <= _BASES[i + 1]:
            h0, T0, P0 = _BASE_STATE[i]
            T, P = _layer_top(T0, P0, L, h - h0)
            break
    else:
        h0, T, P0 = _BASE_STATE[-1]
        P = P0 * math.exp(-G0 * (h - h0) / (R_AIR * T))
    return T, P, P / (R_AIR * T), math.sqrt(GAMMA_AIR * R_AIR * T)
