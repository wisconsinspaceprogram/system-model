import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP  # pyright: ignore[reportMissingImports]  (not in the project venv)
from pint import UnitRegistry  # pyright: ignore[reportMissingImports]  (not in the project venv)
from rocketcea.cea_obj import CEA_Obj  # pyright: ignore[reportMissingImports]  (not in the project venv)

# Create a unit registry
ureg = UnitRegistry()

# -------------------------
# Fluid definition
# -------------------------
fluid = 'Oxygen'

# Assume isothermal LOX tank at boiling point
T0 = 90.0 * ureg.kelvin   # approx. LOX boiling point, 1 atm
Q0 = 0.02                # mostly liquid

# -------------------------
# Storage volume & mass
# -------------------------
volume = (221 * ureg.inch**3).to(ureg.m**3)
m = [10.0 * ureg.kg]

# -------------------------
# State arrays
# -------------------------
T = [T0]
P = []
h = []
rho = []
v = []
quality = [Q0]

# -------------------------
# Thermodynamic properties
# -------------------------
P.append(CP.PropsSI('P', 'T', T0.magnitude, 'Q', Q0, fluid) * ureg.pascal)
h.append(CP.PropsSI('H', 'T', T0.magnitude, 'Q', Q0, fluid) * ureg.joule / ureg.kg)
rho.append(CP.PropsSI('D', 'T', T0.magnitude, 'Q', Q0, fluid) * ureg.kg / ureg.m**3)
v.append(volume / m[0])

print(f"Tank pressure: {P[0].to(ureg.psi):.1f}")
print(f"Density: {rho[0]:.1f}")

# -------------------------
# Mass outflow
# -------------------------
m_out = 5.0 * ureg.kg
m.append(m[0] - m_out)

# -------------------------
# RocketCEA setup (LOX / Isopropanol)
# -------------------------
Pc_psi = 500.0  # chamber pressure in psia (CEA requirement)

cea = CEA_Obj(oxName='LOX', fuelName='Isopropanol')

# -------------------------
# Isp vs Mixture Ratio plot
# -------------------------
plt.figure()

for eps in [5, 4, 3, 2, 1]:
    MR = 0.5
    MR_arr = []
    Isp_arr = []

    while MR < 4.0:
        isp = cea.get_Isp(Pc=Pc_psi, MR=MR, eps=eps)
        MR_arr.append(MR)
        Isp_arr.append(isp)
        MR += 0.02

    plt.plot(MR_arr, Isp_arr, label=f'Area Ratio {eps}')

plt.legend()
plt.grid(True)
plt.xlabel('Mixture Ratio (O/F)')
plt.ylabel('Isp (s)')
plt.title('LOX / Isopropanol Performance')
plt.show()