"""
Nodal flow network and solver.

Unknowns
    * pressure at every internal node
    * mass flow through every element
Residuals
    * conservation of mass at every internal node:   sum(mdot_in) - sum(mdot_out) = 0
    * one pressure-balance residual per element:     element.residual(p_up, p_dn, mdot, ctx) = 0

Boundary nodes (COPV, tank ullages, ambient) have pressures imposed by the
caller - in the transient these come from the capacitance (ODE) states.

The solver is a damped Newton method. Mass-balance rows of the Jacobian are
the exact incidence matrix; element rows are finite-differenced locally on the
handful of unknowns each element touches, so the cost stays linear in the
number of elements no matter how complex an element's internal physics is.

`solve()` also accepts extra design unknowns / equations (e.g. regulator
setpoint, tank pressures, trim-orifice size vs. thrust and mixture ratio)
which are appended to the same Newton system.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from physics.elements import FlowContext

P_SCALE = 1e6   # Pa per unit of pressure unknown / residual
M_SCALE = 1.0   # kg/s per unit of mass-flow unknown / residual


@dataclass
class Node:
    name: str
    boundary: bool = False
    meta: dict = field(default_factory=dict)


@dataclass
class BoundaryConditions:
    pressures: dict                 # boundary node name -> pressure [Pa]
    T_gas: float                    # gas-network stagnation temperature [K]
    accel: float = 9.80665          # axial acceleration [m/s^2]


@dataclass
class DesignVar:
    """Extra unknown appended to the Newton system. Unknown = value / scale."""
    name: str
    get: Callable[[], float]
    set: Callable[[float], None]
    scale: float = 1.0


@dataclass
class DesignEq:
    """Extra residual appended to the Newton system. fn(solution) -> dimensionless residual."""
    name: str
    fn: Callable


class SolveError(RuntimeError):
    pass


class Network:
    def __init__(self):
        self.nodes = {}
        self.elements = []
        self._by_name = {}
        self._final = False

    # ---------------------------------------------------------------- build
    def node(self, name, boundary=False, **meta):
        if name not in self.nodes:
            self.nodes[name] = Node(name, boundary, dict(meta))
        else:
            self.nodes[name].meta.update(meta)
        return name

    def add(self, element, up, dn):
        if element.name in self._by_name:
            raise ValueError(f"duplicate element name {element.name!r}")
        for n in (up, dn):
            if n not in self.nodes:
                self.node(n)
        element.up, element.dn = up, dn
        self.elements.append(element)
        self._by_name[element.name] = element
        self._final = False
        return element

    def series(self, up, items, dn):
        """Chain elements from `up` to `dn`. Items are Element or (Element, outlet_node_name)."""
        chain = []
        current = up
        for i, item in enumerate(items):
            elem, out = item if isinstance(item, tuple) else (item, None)
            if i == len(items) - 1:
                out = dn
            elif out is None:
                out = f"{elem.name}:out"
            self.add(elem, current, out)
            chain.append(elem)
            current = out
        return chain

    def element(self, name):
        return self._by_name[name]

    def finalize(self):
        names = list(self.nodes)
        self.node_index = {n: i for i, n in enumerate(names)}
        self.internal = [n for n in names if not self.nodes[n].boundary]
        self.boundary = [n for n in names if self.nodes[n].boundary]
        self.n_i = len(self.internal)
        self.n_e = len(self.elements)
        self.n = self.n_i + self.n_e
        # unknown column of each node's pressure (-1 for boundary nodes)
        self.p_col = np.full(len(names), -1, dtype=int)
        for k, n in enumerate(self.internal):
            self.p_col[self.node_index[n]] = k
        self.elem_index = {e.name: k for k, e in enumerate(self.elements)}
        self.up_idx = np.array([self.node_index[e.up] for e in self.elements])
        self.dn_idx = np.array([self.node_index[e.dn] for e in self.elements])
        # incidence (internal nodes x elements): +1 flow in, -1 flow out
        A = np.zeros((self.n_i, self.n_e))
        for k, e in enumerate(self.elements):
            if self.p_col[self.dn_idx[k]] >= 0:
                A[self.p_col[self.dn_idx[k]], k] += 1.0
            if self.p_col[self.up_idx[k]] >= 0:
                A[self.p_col[self.up_idx[k]], k] -= 1.0
        self.incidence = A
        self.dep_idx = [[self.elem_index[d] for d in e.depends_on] for e in self.elements]
        for n in self.internal:
            k = self.node_index[n]
            if not (np.any(self.up_idx == k) and np.any(self.dn_idx == k)):
                raise ValueError(f"internal node {n!r} must have both inflow and outflow elements")
        self._final = True

    # ---------------------------------------------------------------- core
    def _unpack(self, x, bc):
        p = np.empty(len(self.nodes))
        for n in self.boundary:
            p[self.node_index[n]] = bc.pressures[n]
        p[[self.node_index[n] for n in self.internal]] = x[:self.n_i] * P_SCALE
        return p, x[self.n_i:self.n] * M_SCALE

    def _ctx(self, m, bc):
        idx = self.elem_index
        return FlowContext(T_gas=bc.T_gas, accel=bc.accel, flow=lambda name: m[idx[name]])

    def residuals(self, x, bc):
        p, m = self._unpack(x, bc)
        ctx = self._ctx(m, bc)
        r = np.empty(self.n)
        r[:self.n_i] = self.incidence @ m / M_SCALE
        for k, e in enumerate(self.elements):
            r[self.n_i + k] = e.residual(p[self.up_idx[k]], p[self.dn_idx[k]], m[k], ctx) / P_SCALE
        return r

    def jacobian(self, x, bc, r0=None):
        if r0 is None:
            r0 = self.residuals(x, bc)
        p, m = self._unpack(x, bc)
        J = np.zeros((self.n, self.n))
        J[:self.n_i, self.n_i:] = self.incidence
        ctx = self._ctx(m, bc)
        for k, e in enumerate(self.elements):
            row = self.n_i + k
            iu, idn = self.up_idx[k], self.dn_idx[k]
            pu, pd, mk = p[iu], p[idn], m[k]
            base = r0[row] * P_SCALE
            for col, which in ((self.p_col[iu], 0), (self.p_col[idn], 1)):
                if col < 0:
                    continue
                h = 1e-7 * max(abs(x[col]), 0.1)
                args = [pu, pd]
                args[which] += h * P_SCALE
                J[row, col] = (e.residual(args[0], args[1], mk, ctx) - base) / P_SCALE / h
            h = 1e-7 * max(abs(x[self.n_i + k]), 1e-3)
            J[row, self.n_i + k] = (e.residual(pu, pd, mk + h * M_SCALE, ctx) - base) / P_SCALE / h
            for j in self.dep_idx[k]:
                if j == k:
                    continue
                h = 1e-7 * max(abs(x[self.n_i + j]), 1e-3)
                m2 = m.copy()
                m2[j] += h * M_SCALE
                ctx2 = self._ctx(m2, bc)
                J[row, self.n_i + j] = (e.residual(pu, pd, mk, ctx2) - base) / P_SCALE / h
        return J

    # ---------------------------------------------------------------- guess
    def initial_guess(self, bc, p_hint=None, m_hint=None):
        """Pressures: hinted nodes fixed, the rest interpolated with a unit-conductance
        Laplacian between boundaries/hints. Flows: hints, else zero."""
        if not self._final:
            self.finalize()
        p_hint = p_hint or {}
        m_hint = m_hint or {}
        fixed = {self.node_index[n]: bc.pressures[n] for n in self.boundary}
        fixed.update({self.node_index[n]: v for n, v in p_hint.items() if n in self.nodes})
        free = [i for i in range(len(self.nodes)) if i not in fixed]
        col = {i: c for c, i in enumerate(free)}
        L = np.zeros((len(free), len(free)))
        b = np.zeros(len(free))
        for iu, idn in zip(self.up_idx, self.dn_idx):
            for a, c in ((iu, idn), (idn, iu)):
                if a in col:
                    L[col[a], col[a]] += 1.0
                    if c in col:
                        L[col[a], col[c]] -= 1.0
                    else:
                        b[col[a]] += fixed[c]
        p = np.empty(len(self.nodes))
        for i, v in fixed.items():
            p[i] = v
        if free:
            p[free] = np.linalg.lstsq(L, b, rcond=None)[0]
        x = np.empty(self.n)
        x[:self.n_i] = [p[self.node_index[n]] / P_SCALE for n in self.internal]
        x[self.n_i:] = [m_hint.get(e.name, 0.0) / M_SCALE for e in self.elements]
        return x

    # ---------------------------------------------------------------- solve
    def solve(self, bc, x0=None, design_vars=(), design_eqs=(), tol=1e-9, maxiter=60,
              p_hint=None, m_hint=None):
        if not self._final:
            self.finalize()
        if len(design_vars) != len(design_eqs):
            raise ValueError("number of design variables must equal number of design equations")
        if x0 is None:
            x0 = self.initial_guess(bc, p_hint, m_hint)
        nv = len(design_vars)
        z = np.concatenate([x0, [v.get() / v.scale for v in design_vars]])

        def set_vars(zz):
            for v, val in zip(design_vars, zz[self.n:]):
                v.set(val * v.scale)

        def F(zz):
            set_vars(zz)
            x = zz[:self.n]
            r = self.residuals(x, bc)
            if nv:
                sol = self._solution(x, bc)
                r = np.concatenate([r, [eq.fn(sol) for eq in design_eqs]])
            return r

        def J(zz, r0):
            set_vars(zz)
            x = zz[:self.n]
            Jn = self.jacobian(x, bc, r0[:self.n])
            if not nv:
                return Jn
            Jf = np.zeros((self.n + nv, self.n + nv))
            Jf[:self.n, :self.n] = Jn
            # design-variable columns (all rows)
            for j in range(nv):
                h = 1e-7 * max(abs(zz[self.n + j]), 1e-2)
                z2 = zz.copy()
                z2[self.n + j] += h
                Jf[:, self.n + j] = (F(z2) - r0) / h
            set_vars(zz)
            # design-equation rows (network columns)
            for c in range(self.n):
                h = 1e-7 * max(abs(x[c]), 1e-2)
                x2 = x.copy()
                x2[c] += h
                sol = self._solution(x2, bc)
                Jf[self.n:, c] = ([eq.fn(sol) for eq in design_eqs] - r0[self.n:]) / h
            return Jf

        z, r, it = _newton(F, J, z, tol, maxiter)
        set_vars(z)
        converged = np.max(np.abs(r)) < tol
        sol = self._solution(z[:self.n], bc)
        sol.converged, sol.residual_norm, sol.iterations = converged, float(np.max(np.abs(r))), it
        if not converged:
            worst = int(np.argmax(np.abs(r)))
            raise SolveError(f"network did not converge (|r|max={sol.residual_norm:.2e} at "
                             f"{self._row_name(worst, design_eqs)})")
        return sol

    def _row_name(self, i, design_eqs):
        if i < self.n_i:
            return f"mass balance @ node {self.internal[i]}"
        if i < self.n:
            return f"element {self.elements[i - self.n_i].name}"
        return f"design eq {design_eqs[i - self.n].name}"

    def _solution(self, x, bc):
        p, m = self._unpack(x, bc)
        return NetworkSolution(self, p, m, bc, x.copy())


def _newton(F, J, z, tol, maxiter):
    r = F(z)
    nr = np.linalg.norm(r)
    for it in range(1, maxiter + 1):
        if np.max(np.abs(r)) < tol:
            return z, r, it - 1
        Jz = J(z, r)
        try:
            dz = np.linalg.solve(Jz, -r)
        except np.linalg.LinAlgError:
            dz = np.linalg.lstsq(Jz, -r, rcond=None)[0]
        alpha = 1.0
        while True:
            z_new = z + alpha * dz
            r_new = F(z_new)
            n_new = np.linalg.norm(r_new)
            if np.all(np.isfinite(r_new)) and (n_new < (1.0 - 1e-4 * alpha) * nr or alpha < 1e-3):
                break
            alpha *= 0.5
        z, r, nr = z_new, r_new, n_new
    return z, r, maxiter


class NetworkSolution:
    def __init__(self, net, p, m, bc, x):
        self.net, self._p, self._m, self.bc, self.x = net, p, m, bc, x
        self.converged, self.residual_norm, self.iterations = True, 0.0, 0

    def pressure(self, node):
        return float(self._p[self.net.node_index[node]])

    def flow(self, element):
        return float(self._m[self.net.elem_index[element]])

    @property
    def pressures(self):
        return {n: float(self._p[i]) for n, i in self.net.node_index.items()}

    @property
    def flows(self):
        return {e.name: float(self._m[k]) for k, e in enumerate(self.net.elements)}

    def element_state(self, name):
        net = self.net
        k = net.elem_index[name]
        e = net.elements[k]
        pu, pd = self._p[net.up_idx[k]], self._p[net.dn_idx[k]]
        ctx = net._ctx(self._m, self.bc)
        out = {"element": e, "p_up": float(pu), "p_dn": float(pd), "dp": float(pu - pd),
               "mdot": float(self._m[k])}
        out.update(e.info(pu, pd, self._m[k], ctx))
        return out
