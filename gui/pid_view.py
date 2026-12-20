"""
Interactive P&ID (nodal network) viewer.

Draws the PropulsionSystem network built in model/system.py as a schematic:
components (network elements) as P&ID-style symbols, network nodes as dots
(vessels for the COPV, tanks and chamber), and wires colored by fluid.

  * click a component or node     -> its type, specifications, connections and
                                      solved state in the inspector panel
  * double-click a connection row -> jump to that component / node
  * mouse wheel                    -> zoom (about the cursor); drag -> pan
  * time slider (after a blowdown) -> values at any time in the burn

The layout is computed from the branch lists in PropulsionSystem, so adding
or removing components in model/system.py (or switching to the test-stand
venturis) is picked up automatically.
"""

import math
from typing import Any
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from config.specs import INCH, LBF, PSI, relief_settings
from physics import elements as el
from physics.engine import ThrustChamber
from model.system import PROPS

# palette (matches output/report.py)
C_LOX, C_IPA, C_GAS = "#2a78d6", "#eb6834", "#1baf7a"
C_INK, C_INK2, C_MUTED, C_GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
C_BG, C_PANEL, C_SEL, C_NEIGH = "#fcfcfb", "#ffffff", "#7b3fe4", "#c9b3f5"
TINT = {C_LOX: "#d7e6f8", C_IPA: "#fbe0d4", C_GAS: "#d3f0e5", C_INK: "#eeeeec"}
MM = 1e-3


def fluid_color(fluid):
    if fluid is None:
        return C_INK
    if fluid.compressible:
        return C_GAS
    return C_LOX if fluid.name.upper().startswith("LOX") else C_IPA


# ======================================================================= layout
class Layout:
    """Positions in abstract units (1 unit = spacing between adjacent components)."""

    def __init__(self, system):
        self.system = system
        net = system.net
        self.elem = {}          # element name -> (x, y)
        self.node = {}          # node name -> (x, y)
        self.port = {}          # (node, element) -> (x, y) where the wire meets the node
        self.elbow = {}         # (node, element) -> "vh" (vertical first) else "hv"
        self.vessels = []       # dicts: kind, node, x, y0, y1, w, color, label
        self.label_above = set()    # element names whose label goes above the symbol
        b = system.branches

        # ---- pressurant trunk: COPV -> manifold, left to right on row 0
        self.vessels.append(dict(kind="copv", node="copv", x=0.0, y0=-0.6, y1=0.6, w=0.7,
                                 color=C_GAS, label="GN2\nbottle" if hasattr(system.cfg, "stand") else "COPV"))
        x = 1.1
        for e in b["press_main"]:
            self.elem[e.name] = (x, 0.0)
            x += 1.0
        self.port[("copv", b["press_main"][0].name)] = (0.35, 0.0)
        xa = x - 0.4
        self.node["press_manifold"] = (xa, 0.0)

        # ---- pressurant branches: manifold -> tanks, right to left
        y_row = {"lox": 1.35, "ipa": 2.55}
        x_first = {"lox": xa, "ipa": xa + 0.6}
        x_end = xa
        for p in PROPS:
            chain = b[f"press_{p}"]
            for j, e in enumerate(chain):
                self.elem[e.name] = (x_first[p] - j, y_row[p])
            x_end = min(x_end, x_first[p] - (len(chain) - 1))

        # ---- tanks (IPA inner, LOX outer so no wires cross)
        x_ti = x_end - 1.15
        tank = {"ipa": dict(x=x_ti, top=y_row["ipa"] + 0.45, bottom=y_row["ipa"] + 2.0),
                "lox": dict(x=x_ti - 1.3, top=y_row["lox"] + 0.45, bottom=y_row["ipa"] + 3.5)}
        for p in PROPS:
            t = tank[p]
            color = C_LOX if p == "lox" else C_IPA
            self.vessels.append(dict(kind="tank", node=f"{p}_ullage", outlet=f"{p}_tank_outlet", prop=p,
                                     x=t["x"], y0=t["top"], y1=t["bottom"], w=0.75, color=color,
                                     label=f"{p.upper()}\ntank"))
            self.node[f"{p}_ullage"] = (t["x"], 0.5 * (t["top"] + t["bottom"]))
            self.node[f"{p}_tank_outlet"] = (t["x"], t["bottom"])
            self.port[(f"{p}_ullage", b[f"press_{p}"][-1].name)] = (t["x"], t["top"])

        # ---- feeds: tank outlet -> injector manifold, left to right
        y_feed = {p: tank[p]["bottom"] + 0.6 for p in PROPS}
        feeds = {p: [e for e in b[f"feed_{p}"] if e.dn != "chamber"] for p in PROPS}
        injs = {p: [e for e in b[f"feed_{p}"] if e.dn == "chamber"] for p in PROPS}
        for p in PROPS:
            for j, e in enumerate(feeds[p]):
                self.elem[e.name] = (x_ti + j, y_feed[p])
            self.elbow[(f"{p}_tank_outlet", feeds[p][0].name)] = "vh"
            self.node[f"{p}_manifold"] = (x_ti + len(feeds[p]) - 1 + 0.55, y_feed[p])
        x_inj = x_ti + max(len(f) for f in feeds.values()) - 1 + 1.25
        ys = []
        for p in PROPS:
            offs = [0.0] if len(injs[p]) == 1 else [-0.4 + 0.8 * i / (len(injs[p]) - 1) for i in range(len(injs[p]))]
            for e, off in zip(injs[p], offs):
                self.elem[e.name] = (x_inj, y_feed[p] + off)
                self.elbow[(f"{p}_manifold", e.name)] = "vh"
                ys.append(y_feed[p] + off)
            if len(injs[p]) > 1:
                self.label_above.add(injs[p][0].name)

        # ---- chamber, nozzle, ambient
        x_ch = x_inj + 1.15
        y0, y1 = min(ys) - 0.35, max(ys) + 0.35
        yc = 0.5 * (y0 + y1)
        self.vessels.append(dict(kind="chamber", node="chamber", x=x_ch, y0=y0, y1=y1, w=0.7, color=C_INK,
                                 label="Chamber"))
        self.node["chamber"] = (x_ch, yc)
        for p in PROPS:
            for e in injs[p]:
                self.port[("chamber", e.name)] = (x_ch - 0.35, self.elem[e.name][1])
        noz = system.nozzle
        self.elem[noz.name] = (x_ch + 0.95, yc)
        self.port[("chamber", noz.name)] = (x_ch + 0.35, yc)
        self.node["ambient"] = (x_ch + 1.9, yc)

        # ---- anything not placed above (future topology changes): a row underneath
        y_extra = max(y_feed.values()) + 1.2
        xx = 0.0
        for e in net.elements:
            if e.name not in self.elem:
                self.elem[e.name] = (xx, y_extra)
                xx += 1.0

        # ---- internal nodes between two components on the same row -> midpoint
        for n in net.nodes:
            if n in self.node:
                continue
            ins = [e for e in net.elements if e.dn == n]
            outs = [e for e in net.elements if e.up == n]
            if ins and outs:
                (x1, y1_), (x2, y2) = self.elem[ins[0].name], self.elem[outs[0].name]
                self.node[n] = ((x1 + x2) / 2, (y1_ + y2) / 2) if y1_ == y2 else (x1 + 0.5, y1_)
            else:
                e = (ins or outs)[0]
                self.node[n] = (self.elem[e.name][0] + 0.5, self.elem[e.name][1])

        xs = [p[0] for p in list(self.elem.values()) + list(self.node.values())]
        ys_ = [p[1] for p in list(self.elem.values()) + list(self.node.values())]
        for v in self.vessels:
            xs += [v["x"] - v["w"] / 2, v["x"] + v["w"] / 2]
            ys_ += [v["y0"], v["y1"]]
        self.bbox = (min(xs) - 0.6, min(ys_) - 0.7, max(xs) + 0.6, max(ys_) + 0.8)

    def node_port(self, node, elem):
        return self.port.get((node, elem), self.node[node])


# ======================================================================= component info
DESCRIPTIONS = {
    "Pipe": "Straight tube: Darcy-Weisbach friction (Churchill f) plus lumped 90-degree bends (Crane).",
    "Tee": "Tee fitting (Crane): run K = 20 f_T, branch K = 60 f_T. Closed side branch carries no flow.",
    "InstrumentPort": "PT and/or TC port on a run tee; a TC probe adds a cylinder-in-crossflow blockage loss.",
    "MinorLoss": "Fixed-K loss (entrance, exit, sudden expansion) on the stated diameter.",
    "Bend": "Tube bend (Crane K vs r/D).",
    "Valve": "Ball valve characterized by Cv.",
    "CheckValve": "Check valve: Cv plus cracking pressure; reverse flow is blocked.",
    "Regulator": "Pressure regulator: locked up / regulating / wide open (compressible orifice of the Cv), "
                 "with flow droop and supply-pressure effect.",
    "OrificeArray": "N parallel holes discharging into a plenum (pressurant diffuser).",
    "InjectorOrifices": "Injector orifices discharging into the chamber.",
    "Venturi": "Cavitating-check venturi flowmeter (test stand): Cd-implied convergent loss + conical diffuser.",
    "Diffuser": "Conical expansion.",
    "Orifice": "Sharp-edged orifice plate (ISO 5167 permanent loss).",
    "ThrustChamber": "Choked throat: p_c = eta_c* c*(p_c, MR) mdot / A_t, with CEA tables. Closes the network.",
}

NODE_DESCRIPTIONS = {
    "copv": "Pressurant bottle (COPV in flight, GN2 bottle on the stand). Boundary node: pressure from the adiabatic blowdown ODE.",
    "ambient": "Ambient back-pressure. Boundary node.",
    "chamber": "Combustion chamber. Pressure set by the choked-throat closure.",
    "press_manifold": "Pressurant manifold: splits regulator outflow between the two tanks.",
}


def _fmt(v, unit="", digits=4):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{digits}g} {unit}".strip()


def element_specs(e, cfg):
    """[(label, value)] of the static specifications of an element."""
    s = [("type", type(e).__name__)]
    if e.fluid is not None:
        s.append(("fluid", e.fluid.name))
    if isinstance(e, el.Pipe):
        s += [("length", f"{e.length:.3g} m ({e.length/INCH:.1f} in)"),
              ("inner diameter", f"{e.diameter/INCH:.3f} in ({e.diameter/MM:.2f} mm)"),
              ("roughness", f"{e.roughness*1e6:.2g} um"),
              ("90-deg bends", f"{e.n_bends} at r/D {e.bend_r_over_d:g}"),
              ("fitting K", f"{e.K_fittings:.3f}"),
              ("elevation change", f"{e.rise:+.3g} m")]
    elif isinstance(e, el.Valve):
        s += [("port diameter", f"{math.sqrt(4 * e.flow_area / math.pi)/INCH:.3f} in"),
              ("Cv", f"{e.cda_full / el.CV_TO_CDA:.3g}"),
              ("CdA", f"{e.cda_full/MM**2:.2f} mm^2"),
              ("open fraction", f"{e.open_fraction:g}")]
        if isinstance(e, el.CheckValve):
            s.append(("cracking pressure", f"{e.crack_pressure/PSI:.2f} psi"))
    elif isinstance(e, el.Venturi):
        s += [("inlet diameter", f"{e.inlet_d/INCH:.3f} in"),
              ("throat diameter", f"{e.throat_d/INCH:.4f} in ({e.throat_d/MM:.2f} mm)"),
              ("beta", f"{e.throat_d/e.inlet_d:.3f}"), ("Cd", f"{e.cd:.3f}"),
              ("diffuser included angle", f"{e.diffuser_angle_deg:g} deg")]
    elif isinstance(e, el.OrificeArray):
        s += [("holes", f"{e.n_holes} x {e.d/MM:.3f} mm ({e.d/INCH:.4f} in)"), ("Cd", f"{e.cd:.3g}"),
              ("total CdA", f"{e.cda/MM**2:.2f} mm^2")]
    elif isinstance(e, el.MinorLoss):
        s += [("diameter", f"{math.sqrt(4 * e.flow_area / math.pi)/INCH:.3f} in"), ("K", f"{e.K:.3f}")]
        if isinstance(e, el.Tee):
            s.append(("flow path", e.path))
        if isinstance(e, el.InstrumentPort):
            s.append(("instrument", "PT + TC" if e.has_tc else "PT"))
    elif isinstance(e, el.Regulator):
        s += [("wide-open Cv", f"{e.cda / el.CV_TO_CDA:.3g}"),
              ("setpoint", _fmt(e.set_pressure / PSI if e.set_pressure else None, "psia") +
               ("" if e.set_pressure else " (solved)")),
              ("supply-pressure effect", f"{e.spe*1000:.0f} psi per 1000 psi inlet drop"),
              ("droop model", type(e.droop).__name__ if callable(e.droop) else f"{e.droop:g} Pa/(kg/s)"),
              ("reference inlet", _fmt(e.p_in_ref / PSI if e.p_in_ref else None, "psia"))]
    elif isinstance(e, ThrustChamber):
        eng = cfg.engine
        at = e.throat_area
        s += [("propellants", f"{eng.cea_ox} / {eng.cea_fuel}"),
              ("throat diameter", "solved at run" if not at or math.isnan(at) else
               f"{math.sqrt(4 * at / math.pi)/INCH:.4f} in"),
              ("expansion ratio", f"{eng.expansion_ratio:g}"),
              ("contraction ratio", f"{eng.contraction_ratio:g}"),
              ("eta c*", f"{e.eta_cstar:g}"), ("eta C_F", f"{e.eta_cf:g}"),
              ("MR basis", "incl. film" if e.mr_includes_film else "core fuel only")]
    return s


def node_specs(name, system):
    cfg, net = system.cfg, system.net
    node = net.nodes[name]
    s = [("kind", "boundary (imposed pressure)" if node.boundary else "internal (solved pressure)")]
    if name == "copv":
        c = cfg.copv
        s += [("volume", f"{c.volume*1e3:.2f} L"), ("fill pressure", f"{c.pressure/PSI:.0f} psia"),
              ("fill temperature", f"{c.temperature:.0f} K"), ("gas", cfg.fluids.pressurant.name)]
    for p in PROPS:
        if name in (f"{p}_ullage", f"{p}_tank_outlet"):
            t, liq = system.tank(p), system.liquid(p)
            s += [("propellant", f"{liq.name}, rho {liq.rho:g} kg/m^3"),
                  ("inner diameter", f"{t.inner_diameter/INCH:.3f} in"),
                  ("volume", "sized at run" if t.volume is None else f"{t.volume*1e3:.2f} L"),
                  ("initial ullage temp", f"{t.ullage_temperature:.0f} K")]
            if name.endswith("tank_outlet"):
                s.append(("pressure", "ullage + rho a h (liquid head)"))
    if name == "ambient":
        s.append(("pressure", f"{cfg.engine.ambient_pressure/PSI:.2f} psia"))
    rv = relief_settings(cfg).get(name)
    if rv:
        s.append(("relief valve set", f"{rv/PSI:.0f} psia"))
    return s


STATE_UNITS = {   # info() key -> (label, scale, unit)
    "p_up": ("p in", PSI, "psia"), "p_dn": ("p out", PSI, "psia"), "dp": ("dp", PSI, "psi"),
    "mdot": ("mass flow", 1.0, "kg/s"), "velocity": ("velocity", 1.0, "m/s"), "rho": ("density", 1.0, "kg/m^3"),
    "Re": ("Reynolds", 1.0, ""), "mach": ("Mach", 1.0, ""), "dp_over_p": ("dp/p", 0.01, "%"),
    "mode": ("mode", None, ""), "capacity": ("capacity", 1.0, "kg/s"), "p_target": ("target", PSI, "psia"),
    "droop": ("droop", PSI, "psi"), "thrust": ("thrust", LBF, "lbf"), "mixture_ratio": ("MR", 1.0, ""),
    "isp": ("Isp", 1.0, "s"), "cstar": ("c* (ideal)", 1.0, "m/s"), "cf": ("C_F", 1.0, ""),
    "t_comb": ("T_comb", 1.0, "K"), "dp_measured": ("venturi dP", PSI, "psi"),
    "p_throat": ("throat static p", PSI, "psia"), "throat_velocity": ("throat velocity", 1.0, "m/s"),
    "recovery": ("pressure recovery", 0.01, "%"), "cavitation_margin": ("cavitation margin", PSI, "psi"),
}


def format_state(d):
    out = []
    for k, v in d.items():
        if k == "element":
            continue
        label, scale, unit = STATE_UNITS.get(k, (k, 1.0, ""))
        if scale is None or isinstance(v, str):
            out.append((label, str(v)))
        else:
            out.append((label, _fmt(v / scale, unit, 5)))
    return out


LABEL_OVERRIDES = {"line_tank_valve": "line\ntank→valve", "line_valve_injector": "line\nvalve→inj.",
                   "pt_tc": "PT/TC", "reg_out_pt": "reg out\nPT"}


def short_label(name):
    for pre in ("copv_", "press_", "lox_", "ipa_"):
        if name.startswith(pre) and len(name) > len(pre) + 2:
            name = name[len(pre):]
            break
    if name in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[name]
    words, lines, cur = name.replace("_", " ").split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > 11:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines[:3])


# ======================================================================= window
class PIDWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("P&ID - nodal network")
        w, h = min(1550, int(self.winfo_screenwidth() * 0.94)), min(880, int(self.winfo_screenheight() * 0.85))
        self.geometry(f"{w}x{h}+40+40")
        self.minsize(900, 560)
        # set by show(); Any so the drawing code needn't re-check them for None
        self.system: Any = None         # model.system.PropulsionSystem
        self.design: Any = None         # model.design.DesignResult
        self.blowdown: Any = None       # model.blowdown.BlowdownResult
        self.layout: Any = None         # Layout
        self.scale, self.ox, self.oy = 60.0, 20.0, 20.0
        self.selected = None            # ("elem"|"node", name)
        self._nav = {}                  # tree iid -> ("elem"|"node", name)
        self._drag = None
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side="top", fill="x")
        ttk.Label(top, text="Find:").pack(side="left")
        self.find = ttk.Combobox(top, width=30, state="readonly")
        self.find.pack(side="left", padx=(4, 12))
        self.find.bind("<<ComboboxSelected>>", self._on_find)
        ttk.Button(top, text="Fit", command=self.fit, width=6).pack(side="left")
        self.show_p = tk.BooleanVar(value=True)
        self.show_m = tk.BooleanVar(value=False)
        self.show_lbl = tk.BooleanVar(value=True)
        for text, var in (("Labels", self.show_lbl), ("Node pressures", self.show_p), ("Flows", self.show_m)):
            ttk.Checkbutton(top, text=text, variable=var, command=self.redraw).pack(side="left", padx=(10, 0))
        self.source = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.source, foreground=C_INK2).pack(side="right")

        self.time_bar = ttk.Frame(self, padding=(8, 0, 8, 4))
        self.time_mode = tk.StringVar(value="design")
        ttk.Radiobutton(self.time_bar, text="Design point (T-0)", variable=self.time_mode, value="design",
                        command=self._on_time).pack(side="left")
        ttk.Radiobutton(self.time_bar, text="Blowdown at", variable=self.time_mode, value="blowdown",
                        command=self._on_time).pack(side="left", padx=(10, 4))
        self.t_index = tk.IntVar(value=0)
        self.t_scale = ttk.Scale(self.time_bar, from_=0, to=1, orient="horizontal", variable=self.t_index,
                                 command=lambda v: self._on_time(int(float(v))))
        self.t_scale.pack(side="left", fill="x", expand=True, padx=4)
        self.t_label = ttk.Label(self.time_bar, text="t = 0.00 s", width=12)
        self.t_label.pack(side="left")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        cframe = ttk.Frame(body)
        self.canvas = tk.Canvas(cframe, background=C_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.StringVar(value="Click a component or node. Wheel: zoom, drag: pan.")
        ttk.Label(cframe, textvariable=self.status, foreground=C_INK2, padding=(8, 3)).pack(fill="x")
        self._legend(cframe)
        body.add(cframe, weight=4)

        side = ttk.Frame(body, padding=(8, 4, 8, 8))
        self.title_var = tk.StringVar(value="Nothing selected")
        ttk.Label(side, textvariable=self.title_var, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.desc_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.desc_var, wraplength=420, foreground=C_INK2,
                  justify="left").pack(anchor="w", pady=(2, 6), fill="x")
        tf = ttk.Frame(side)
        tf.pack(fill="both", expand=True)
        style = ttk.Style(self)
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        style.configure("PID.Treeview", rowheight=int(line * 1.35))
        self.tree = ttk.Treeview(tf, columns=("value",), show="tree headings", selectmode="browse",
                                 style="PID.Treeview")
        self.tree.heading("#0", text="Property")
        self.tree.heading("value", text="Value")
        self.tree.column("#0", width=200, stretch=False)
        self.tree.column("value", width=230, stretch=True)
        ys = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ys.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="left", fill="y")
        self.tree.tag_configure("section", font=("Segoe UI", 9, "bold"))
        self.tree.tag_configure("link", foreground=C_SEL)
        self.tree.bind("<Double-1>", self._on_tree_nav)
        self.tree.bind("<Return>", self._on_tree_nav)
        ttk.Label(side, text="Double-click a connection to jump to it.", foreground=C_MUTED).pack(anchor="w")
        body.add(side, weight=1)

        c = self.canvas
        c.bind("<Configure>", lambda e: self.fit() if self._first_fit else None)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._zoom(e.x, e.y, 1.15))
        c.bind("<Button-5>", lambda e: self._zoom(e.x, e.y, 1 / 1.15))
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Motion>", self._on_motion)
        self._first_fit = True

    def _legend(self, parent):
        f = ttk.Frame(parent, padding=(8, 0, 8, 6))
        f.pack(fill="x")
        for color, text in ((C_GAS, "GN2 pressurant"), (C_LOX, "LOX"), (C_IPA, "IPA"), (C_INK, "combustion gas")):
            cv = tk.Canvas(f, width=26, height=12, highlightthickness=0, background=C_BG)
            cv.create_line(2, 6, 24, 6, fill=color, width=3)
            cv.pack(side="left")
            ttk.Label(f, text=text, foreground=C_INK2).pack(side="left", padx=(2, 12))
        ttk.Label(f, text="dot = network node    symbol = component", foreground=C_MUTED).pack(side="right")

    # ------------------------------------------------------------------ data
    def load(self, system, design=None, blowdown=None, source=""):
        changed = self.system is None or set(system.net.nodes) != set(self.system.net.nodes) \
            or [e.name for e in system.net.elements] != [e.name for e in self.system.net.elements]
        self.system, self.design, self.blowdown = system, design, blowdown
        self.layout = Layout(system)
        self.source.set(source)
        names = [f"component: {e.name}" for e in system.net.elements] + \
                [f"node: {n}" for n in system.net.nodes]
        self.find["values"] = names
        if blowdown is not None:
            self.time_bar.pack(side="top", fill="x", after=self.find.master)
            self.t_scale.configure(to=len(blowdown.t) - 1)
        else:
            self.time_bar.pack_forget()
            self.time_mode.set("design")
        if self.selected and not self._exists(self.selected):
            self.selected = None
        if changed or self._first_fit:
            self.fit()
        else:
            self.redraw()
        self._show_details()

    def _exists(self, sel):
        kind, name = sel
        return name in (self.system.net.nodes if kind == "node" else self.system.net._by_name)

    def _t_idx(self):
        if self.blowdown is None or self.time_mode.get() != "blowdown":
            return None
        return min(int(self.t_index.get()), len(self.blowdown.t) - 1)

    def node_pressure(self, n):
        i = self._t_idx()
        if i is not None:
            return float(self.blowdown[f"p:{n}"][i])
        if self.design is not None:
            return self.design.solution.pressure(n)
        return None

    def elem_flow(self, name):
        i = self._t_idx()
        if i is not None:
            return float(self.blowdown[f"mdot:{name}"][i])
        if self.design is not None:
            return self.design.solution.flow(name)
        return None

    # ------------------------------------------------------------------ view transforms
    def X(self, x):
        return self.ox + x * self.scale

    def Y(self, y):
        return self.oy + y * self.scale

    def fit(self):
        if self.layout is None:
            return
        c = self.canvas
        w, h = max(c.winfo_width(), 200), max(c.winfo_height(), 200)
        if w <= 200 and h <= 200:
            return
        x0, y0, x1, y1 = self.layout.bbox
        self.scale = min(w / (x1 - x0), h / (y1 - y0))
        self.ox = (w - (x1 - x0) * self.scale) / 2 - x0 * self.scale
        self.oy = (h - (y1 - y0) * self.scale) / 2 - y0 * self.scale
        self._first_fit = False
        self.redraw()

    def _zoom(self, cx, cy, f):
        new = min(max(self.scale * f, 15.0), 400.0)
        f = new / self.scale
        self.ox = cx - (cx - self.ox) * f
        self.oy = cy - (cy - self.oy) * f
        self.scale = new
        self.redraw()

    def _on_wheel(self, e):
        self._zoom(e.x, e.y, 1.15 if e.delta > 0 else 1 / 1.15)

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.layout is None:
            return
        L, s = self.layout, self.scale
        self._font = ("Segoe UI", max(6, min(11, int(s / 9))))
        self._font_b = ("Segoe UI", max(7, min(12, int(s / 8))), "bold")
        net = self.system.net

        for v in L.vessels:
            self._draw_vessel(v)
        for e in net.elements:
            self._draw_wires(e)
        for e in net.elements:
            self._draw_element(e)
        for n, (x, y) in L.node.items():
            if any(v["node"] == n for v in L.vessels) or n == "ambient":
                continue
            r = max(2.5, 0.055 * s) * (1.5 if n == "press_manifold" else 1.0)
            c.create_oval(self.X(x) - r, self.Y(y) - r, self.X(x) + r, self.Y(y) + r, fill=C_INK2,
                          outline=C_BG, width=1, tags=("item", f"node:{n}"))
        self._draw_ambient()
        self._draw_values()
        self._draw_selection()

    def _wire(self, pts, color, tag):
        flat = [v for x, y in pts for v in (self.X(x), self.Y(y))]
        w = max(1.5, self.scale / 24)
        self.canvas.create_line(*flat, fill=color, width=w, capstyle="round", joinstyle="round",
                                tags=("wire", tag))

    def _route(self, a, b, how):
        (x1, y1), (x2, y2) = a, b
        if abs(x1 - x2) < 1e-9 or abs(y1 - y2) < 1e-9:
            return [a, b]
        return [a, (x1, y2), b] if how == "vh" else [a, (x2, y1), b]

    def _draw_wires(self, e):
        L = self.layout
        color = fluid_color(e.fluid)
        p = L.elem[e.name]
        a = L.node_port(e.up, e.name)
        b = L.node_port(e.dn, e.name)
        tag = f"wire:{e.name}"
        self._wire(self._route(a, p, L.elbow.get((e.up, e.name), "hv")), color, tag)
        self._wire(self._route(p, b, "hv" if L.elbow.get((e.dn, e.name)) != "vh" else "vh"), color, tag)

    def _flow_dir(self, e):
        """+1 if the element's flow runs left->right on the drawing, -1 otherwise."""
        L = self.layout
        xu = L.node_port(e.up, e.name)[0]
        xd = L.node_port(e.dn, e.name)[0]
        return 1 if xd >= xu else -1

    def _draw_element(self, e):
        c, s = self.canvas, self.scale
        x, y = self.layout.elem[e.name]
        cx, cy = self.X(x), self.Y(y)
        tags = ("item", f"elem:{e.name}")
        col = fluid_color(e.fluid)
        tint = TINT[col]
        lw = max(1.0, s / 45)
        d = self._flow_dir(e)
        w, h = 0.24 * s, 0.16 * s

        if isinstance(e, el.Regulator):
            c.create_polygon(cx - w, cy - h, cx - w, cy + h, cx + w, cy - h, cx + w, cy + h, fill="white",
                             outline=C_INK, width=lw, tags=tags)
            c.create_line(cx, cy, cx, cy - 1.7 * h, fill=C_INK, width=lw, tags=tags)
            c.create_arc(cx - 0.9 * w, cy - 2.6 * h, cx + 0.9 * w, cy - 1.0 * h, start=0, extent=180,
                         fill=tint, outline=C_INK, width=lw, style="chord", tags=tags)
            c.create_line(cx - 1.2 * w, cy + 1.3 * h, cx + 1.2 * w, cy - 2.4 * h, fill=C_INK2, width=lw,
                          arrow="last", arrowshape=(6, 7, 3), tags=tags)
        elif isinstance(e, el.CheckValve):
            c.create_polygon(cx - w * d, cy - h, cx - w * d, cy + h, cx + w * d * 0.6, cy, fill=C_INK2,
                             outline=C_INK, width=lw, tags=tags)
            c.create_line(cx + w * d * 0.75, cy - h, cx + w * d * 0.75, cy + h, fill=C_INK, width=2 * lw,
                          tags=tags)
            c.create_rectangle(cx - w * 1.15, cy - h * 1.35, cx + w * 1.15, cy + h * 1.35, outline=C_INK,
                               width=lw, tags=tags)
        elif isinstance(e, el.Valve):
            c.create_polygon(cx - w, cy - h, cx - w, cy + h, cx + w, cy - h, cx + w, cy + h, fill="white",
                             outline=C_INK, width=lw, tags=tags)
            r = 0.07 * s
            c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=C_INK, outline=C_INK, tags=tags)
        elif isinstance(e, el.Venturi):
            c.create_polygon(cx - 1.2 * w, cy - h, cx - 0.1 * w, cy - 0.35 * h, cx + 0.1 * w, cy - 0.35 * h,
                             cx + 1.2 * w, cy - h, cx + 1.2 * w, cy + h, cx + 0.1 * w, cy + 0.35 * h,
                             cx - 0.1 * w, cy + 0.35 * h, cx - 1.2 * w, cy + h, fill=tint, outline=C_INK,
                             width=lw, tags=tags)
        elif isinstance(e, el.OrificeArray):
            g = 0.06 * s
            for dx in (-g, g):
                c.create_line(cx + dx, cy - 1.4 * h, cx + dx, cy + 1.4 * h, fill=C_INK, width=2 * lw, tags=tags)
            if isinstance(e, el.InjectorOrifices) or "diffuser" in e.name or "inlet" in e.name:
                for k in (-1, 0, 1):
                    c.create_line(cx + g * d, cy + k * 0.5 * h, cx + (g + 0.6 * w) * d, cy + k * 1.1 * h,
                                  fill=col, width=lw, tags=tags)
            c.create_rectangle(cx - 2 * g, cy - 1.5 * h, cx + 2 * g, cy + 1.5 * h, outline="", fill="",
                               tags=tags)
        elif isinstance(e, el.InstrumentPort):
            r = 0.17 * s
            c.create_line(cx, cy, cx, cy - 1.1 * r - 0.08 * s, fill=C_INK, width=lw, tags=tags)
            c.create_oval(cx - r, cy - 2.2 * r - 0.08 * s, cx + r, cy - 0.08 * s, fill="white", outline=C_INK,
                          width=lw, tags=tags)
            c.create_text(cx, cy - 1.1 * r - 0.08 * s, text="PT/TC" if e.has_tc else "PT",
                          font=("Segoe UI", max(5, int(s / 13)), "bold"), fill=C_INK, tags=tags)
            c.create_oval(cx - 0.05 * s, cy - 0.05 * s, cx + 0.05 * s, cy + 0.05 * s, fill=C_INK, tags=tags)
        elif isinstance(e, el.Tee):
            st = 0.22 * s
            c.create_line(cx, cy, cx, cy - st, fill=col, width=max(1.5, s / 24), tags=tags)
            c.create_line(cx - 0.09 * s, cy - st, cx + 0.09 * s, cy - st, fill=C_INK, width=2 * lw, tags=tags)
            c.create_rectangle(cx - 0.07 * s, cy - 0.07 * s, cx + 0.07 * s, cy + 0.07 * s, fill=tint,
                               outline=C_INK, width=lw, tags=tags)
        elif isinstance(e, el.Pipe):
            c.create_rectangle(cx - 1.25 * w, cy - 0.45 * h, cx + 1.25 * w, cy + 0.45 * h, fill=tint,
                               outline=col, width=lw, tags=tags)
            c.create_text(cx, cy, text=f"{e.length:.2g} m", font=("Segoe UI", max(5, int(s / 14))),
                          fill=C_INK2, tags=tags)
        elif isinstance(e, ThrustChamber):
            c.create_polygon(cx - 0.5 * s, cy - 0.2 * s, cx - 0.2 * s, cy - 0.07 * s, cx + 0.3 * s,
                             cy - 0.28 * s, cx + 0.3 * s, cy + 0.28 * s, cx - 0.2 * s, cy + 0.07 * s,
                             cx - 0.5 * s, cy + 0.2 * s, fill=TINT[C_INK], outline=C_INK, width=lw, tags=tags)
        else:   # MinorLoss and anything else
            r = 0.11 * s
            c.create_rectangle(cx - r, cy - r, cx + r, cy + r, fill="white", outline=C_INK, width=lw, tags=tags)
            c.create_text(cx, cy, text="K", font=("Segoe UI", max(5, int(s / 12))), fill=C_INK2, tags=tags)

        if self.show_lbl.get():
            above = e.name in self.layout.label_above
            ty = cy - 0.3 * s if above else (cy + 0.24 * s if not isinstance(e, ThrustChamber) else cy + 0.34 * s)
            c.create_text(cx, ty, text=short_label(e.name), font=self._font, fill=C_INK,
                          anchor="s" if above else "n", justify="center", tags=("label", f"elem:{e.name}"))

    def _draw_vessel(self, v):
        c, s = self.canvas, self.scale
        x0, x1 = self.X(v["x"] - v["w"] / 2), self.X(v["x"] + v["w"] / 2)
        y0, y1 = self.Y(v["y0"]), self.Y(v["y1"])
        lw = max(1.2, s / 35)
        tags = ("item", f"node:{v['node']}")
        tint = TINT[v["color"]]
        if v["kind"] in ("copv", "tank"):
            r = (x1 - x0) / 2
            c.create_rectangle(x0, y0 + r, x1, y1 - r, fill=tint if v["kind"] == "copv" else "white",
                               outline="", tags=tags)
            c.create_oval(x0, y0, x1, y0 + 2 * r, fill=tint if v["kind"] == "copv" else "white", outline="",
                          tags=tags)
            c.create_oval(x0, y1 - 2 * r, x1, y1, fill=tint, outline="", tags=tags)
            if v["kind"] == "tank":
                frac = self._liquid_fraction(v["prop"])
                yl = y1 - r - frac * (y1 - y0 - 2 * r) if frac is not None else y0 + 0.45 * (y1 - y0)
                c.create_rectangle(x0, yl, x1, y1 - r, fill=tint, outline="", tags=tags)
                c.create_line(x0, yl, x1, yl, fill=v["color"], width=lw, dash=(4, 2), tags=tags)
            c.create_arc(x0, y0, x1, y0 + 2 * r, start=0, extent=180, style="arc", outline=C_INK, width=lw,
                         tags=tags)
            c.create_arc(x0, y1 - 2 * r, x1, y1, start=180, extent=180, style="arc", outline=C_INK, width=lw,
                         tags=tags)
            c.create_line(x0, y0 + r, x0, y1 - r, fill=C_INK, width=lw, tags=tags)
            c.create_line(x1, y0 + r, x1, y1 - r, fill=C_INK, width=lw, tags=tags)
            t = c.create_text((x0 + x1) / 2, (y0 + y1) / 2 if v["kind"] == "copv" else y0 + r + 0.25 * s,
                              text=v["label"], font=self._font_b, fill=C_INK, justify="center", tags=tags)
            if v["kind"] == "tank":
                bx = c.bbox(t)
                box = c.create_rectangle(bx[0] - 2, bx[1] - 1, bx[2] + 2, bx[3] + 1, fill="white", outline="",
                                         tags=tags)
                c.tag_lower(box, t)
            if v["kind"] == "tank":
                o = v["outlet"]
                ox, oy = self.X(v["x"]), y1
                rr = max(3.0, 0.07 * s)
                c.create_oval(ox - rr, oy - rr, ox + rr, oy + rr, fill=C_INK2, outline=C_BG,
                              tags=("item", f"node:{o}"))
        else:   # chamber
            c.create_rectangle(x0, y0, x1, y1, fill=TINT[C_INK], outline=C_INK, width=lw, tags=tags)
            c.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=v["label"], font=self._font_b, fill=C_INK,
                          angle=90, tags=tags)

    def _draw_ambient(self):
        c, s = self.canvas, self.scale
        x, y = self.layout.node["ambient"]
        r = 0.28 * s
        c.create_oval(self.X(x) - r, self.Y(y) - r, self.X(x) + r, self.Y(y) + r, outline=C_INK2,
                      dash=(3, 3), fill=C_BG, width=1, tags=("item", "node:ambient"))
        c.create_text(self.X(x), self.Y(y), text="ATM", font=self._font_b, fill=C_INK2,
                      tags=("item", "node:ambient"))

    def _liquid_fraction(self, p):
        if self.design is None:
            return None
        t = self.system.tank(p)
        if t.volume is None:
            return None
        i = self._t_idx()
        m = float(self.blowdown[f"m_liquid:{p}"][i]) if i is not None else self.design.loads[p]
        return max(0.0, min(1.0, m / self.system.liquid(p).rho / t.volume))

    def _draw_values(self):
        if self.design is None:
            return
        c, s, L = self.canvas, self.scale, self.layout
        f = ("Consolas", max(6, min(10, int(s / 10))))
        if self.show_p.get():
            for n, (x, y) in L.node.items():
                p = self.node_pressure(n)
                if p is None:
                    continue
                vx = [v for v in L.vessels if v["node"] == n]
                if vx:
                    v = vx[0]
                    tx, ty, anchor = self.X(v["x"] + v["w"] / 2 + 0.08), self.Y(v["y0"]) + 0.3 * s, "w"
                    if v["kind"] == "copv":
                        tx, ty, anchor = self.X(v["x"]), self.Y(v["y1"]) + 3, "n"
                    elif v["kind"] == "chamber":
                        tx, ty, anchor = self.X(v["x"]), self.Y(v["y0"]) - 4, "s"
                elif n == "ambient":
                    tx, ty, anchor = self.X(x), self.Y(y) + 0.32 * s, "n"
                elif n.endswith("tank_outlet"):
                    tx, ty, anchor = self.X(x) - 0.1 * s, self.Y(y) + 0.1 * s, "ne"
                else:
                    tx, ty, anchor = self.X(x), self.Y(y) - 0.12 * s, "s"
                c.create_text(tx, ty, text=f"{p/PSI:.0f}" if p >= 1000 * PSI else f"{p/PSI:.1f}", font=f, fill=C_SEL, anchor=anchor,
                              tags=("value", f"node:{n}"))
        if self.show_m.get():
            net = self.system.net
            for e in net.elements:
                # flow is identical along a series chain: label only where it can change
                n_in = sum(1 for x in net.elements if x.dn == e.up)
                n_out = sum(1 for x in net.elements if x.up == e.up)
                if not (net.nodes[e.up].boundary or n_in != 1 or n_out != 1):
                    continue
                m = self.elem_flow(e.name)
                if m is None:
                    continue
                x, y = L.elem[e.name]
                txt = f"{m*1e3:.1f} g/s" if (e.fluid is not None and e.fluid.compressible) else f"{m:.3f} kg/s"
                c.create_text(self.X(x) + 0.12 * s, self.Y(y) - 0.3 * s, text=f"ṁ {txt}", font=f,
                              fill=C_INK2, anchor="sw", tags=("value", f"elem:{e.name}"))

    def _draw_selection(self):
        c = self.canvas
        c.delete("halo")
        if not self.selected:
            return
        kind, name = self.selected
        neigh = self._neighbors(kind, name)
        for (k, n), color, width in [((kk, nn), C_NEIGH, 2) for kk, nn in neigh] + [((kind, name), C_SEL, 3)]:
            bb = self._bbox_items(f"{k}:{n}")
            if not bb:
                continue
            pad = 4
            c.create_rectangle(bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad, outline=color, width=width,
                               dash=() if color == C_SEL else (4, 2), tags=("halo",))
        if kind == "elem":
            for item in c.find_withtag(f"wire:{name}"):
                c.itemconfigure(item, width=max(3.0, self.scale / 12))
        c.tag_lower("halo")

    def _bbox_items(self, tag):
        items = [i for i in self.canvas.find_withtag(tag) if "item" in self.canvas.gettags(i)]
        if not items:
            return None
        return self.canvas.bbox(*items)

    def _neighbors(self, kind, name):
        net = self.system.net
        if kind == "elem":
            e = net.element(name)
            return [("node", e.up), ("node", e.dn)]
        return [("elem", e.name) for e in net.elements if name in (e.up, e.dn)]

    # ------------------------------------------------------------------ events
    def _hit(self, ev):
        for item in reversed(self.canvas.find_overlapping(ev.x - 2, ev.y - 2, ev.x + 2, ev.y + 2)):
            for t in self.canvas.gettags(item):
                if t.startswith(("elem:", "node:")) and ("item" in self.canvas.gettags(item)
                                                         or "label" in self.canvas.gettags(item)):
                    k, n = t.split(":", 1)
                    return ("elem" if k == "elem" else "node", n)
        return None

    def _on_motion(self, ev):
        hit = self._hit(ev)
        self.canvas.configure(cursor="hand2" if hit else "")
        if hit:
            kind, name = hit
            if kind == "elem":
                e = self.system.net.element(name)
                self.status.set(f"{type(e).__name__}  {name}   ({e.up} -> {e.dn})")
            else:
                p = self.node_pressure(name)
                self.status.set(f"node  {name}" + (f"   {p/PSI:.1f} psia" if p is not None else ""))

    def _on_press(self, ev):
        self._drag = (ev.x, ev.y, ev.x, ev.y, False)

    def _on_drag(self, ev):
        if not self._drag:
            return
        x0, y0, lx, ly, moved = self._drag
        if not moved and abs(ev.x - x0) + abs(ev.y - y0) < 4:
            return
        self.canvas.move("all", ev.x - lx, ev.y - ly)
        self.ox += ev.x - lx
        self.oy += ev.y - ly
        self._drag = (x0, y0, ev.x, ev.y, True)

    def _on_release(self, ev):
        moved = self._drag and self._drag[4]
        self._drag = None
        if moved:
            return
        hit = self._hit(ev)
        self.select(hit)

    def _on_find(self, _ev=None):
        v = self.find.get()
        kind, name = v.split(": ", 1)
        self.select(("elem" if kind == "component" else "node", name), center=True)

    def _on_tree_nav(self, _ev=None):
        sel = self.tree.selection()
        if sel and sel[0] in self._nav:
            self.select(self._nav[sel[0]], center=True)

    def _on_time(self, idx=None):
        if idx is not None:
            self.t_index.set(idx)
            if self.time_mode.get() != "blowdown":
                self.time_mode.set("blowdown")
        if self.blowdown is not None:
            self.t_label.configure(text=f"t = {self.blowdown.t[self._t_idx() or 0]:.2f} s")
        self.redraw()
        self._show_details()

    def select(self, sel, center=False):
        self.selected = sel
        if sel and center:
            kind, name = sel
            x, y = self.layout.elem[name] if kind == "elem" else self.layout.node[name]
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.ox, self.oy = w / 2 - x * self.scale, h / 2 - y * self.scale
            self.redraw()
        else:
            self._draw_selection()
        self._show_details()

    # ------------------------------------------------------------------ inspector
    def _show_details(self):
        t = self.tree
        t.delete(*t.get_children())
        self._nav = {}
        if not self.selected or self.system is None:
            self.title_var.set("Nothing selected")
            self.desc_var.set("Click a component or node in the diagram, or use Find.")
            return
        kind, name = self.selected
        net, cfg = self.system.net, self.system.cfg

        def section(title, rows):
            sec = t.insert("", "end", text=title, open=True, tags=("section",))
            for label, value, *target in rows:
                iid = t.insert(sec, "end", text=label, values=(value,), tags=("link",) if target else ())
                if target:
                    self._nav[iid] = target[0]
            return sec

        if kind == "elem":
            e = net.element(name)
            self.title_var.set(name)
            self.desc_var.set(DESCRIPTIONS.get(type(e).__name__, ""))
            section("Specifications", element_specs(e, cfg))
            ups = [x for x in net.elements if x.dn == e.up]
            dns = [x for x in net.elements if x.up == e.dn and x is not e]
            rows = [("upstream node", e.up, ("node", e.up)), ("downstream node", e.dn, ("node", e.dn))]
            rows += [("fed by", x.name, ("elem", x.name)) for x in ups]
            rows += [("feeds", x.name, ("elem", x.name)) for x in dns]
            rows += [("parallel with", x.name, ("elem", x.name)) for x in net.elements
                     if x is not e and x.up == e.up and x.dn == e.dn]
            section("Connections", rows)
            state = self._elem_state(e)
            if state:
                section(state[0], state[1])
        else:
            node = net.nodes[name]
            self.title_var.set(name)
            desc = NODE_DESCRIPTIONS.get(name)
            if desc is None:
                p = next((p for p in PROPS if name.startswith(p)), "")
                if name.endswith("_ullage"):
                    desc = f"{p.upper()} tank ullage. Boundary node: pressure from the ullage gas ODE state."
                elif name.endswith("_tank_outlet"):
                    desc = f"{p.upper()} tank outlet: ullage pressure plus liquid head."
                elif name.endswith("_manifold"):
                    desc = f"{p.upper()} injector manifold."
                else:
                    desc = "Network node (junction between components)."
            self.desc_var.set(desc)
            section("Specifications", node_specs(name, self.system))
            rows = [("inflow from", x.name, ("elem", x.name)) for x in net.elements if x.dn == name]
            rows += [("outflow to", x.name, ("elem", x.name)) for x in net.elements if x.up == name]
            if name.endswith("_ullage"):
                rows.append(("tank outlet", name.replace("_ullage", "_tank_outlet"),
                             ("node", name.replace("_ullage", "_tank_outlet"))))
            elif name.endswith("_tank_outlet"):
                rows.append(("tank ullage", name.replace("_tank_outlet", "_ullage"),
                             ("node", name.replace("_tank_outlet", "_ullage"))))
            section("Connections", rows)
            state = self._node_state(name)
            if state:
                section(state[0], state[1])

    def _elem_state(self, e):
        if self.design is None:
            return ("State", [("", "run the model to see solved values")])
        i = self._t_idx()
        if i is None:
            return ("State at design point (T-0)", format_state(self.design.solution.element_state(e.name)))
        r = self.blowdown
        pu, pd, m = r[f"p:{e.up}"][i], r[f"p:{e.dn}"][i], r[f"mdot:{e.name}"][i]
        d = {"p_up": pu, "p_dn": pd, "dp": pu - pd, "mdot": m}
        if isinstance(e, ThrustChamber):
            d.update({k: r[k][i] for k in ("thrust", "mixture_ratio", "isp", "cstar", "cf")})
        if isinstance(e, el.Regulator):
            d.update(mode=r["regulator_mode"][i], droop=r["regulator_droop"][i],
                     capacity=r["regulator_capacity"][i])
        if f"p_throat:{e.name}" in r.data:
            d.update(p_throat=r[f"p_throat:{e.name}"][i], cavitation_margin=r[f"cav_margin:{e.name}"][i])
        return (f"State at t = {r.t[i]:.2f} s", format_state(d))

    def _node_state(self, n):
        if self.design is None:
            return None
        i = self._t_idx()
        p = self.node_pressure(n)
        if p is None:
            return None
        rows = [("pressure", f"{p/PSI:.2f} psia ({p/1e5:.3f} bar)")]
        rv = relief_settings(self.system.cfg).get(n)
        if rv:
            rows.append(("relief margin", f"{(rv - p)/PSI:.1f} psi"))
        if i is None:
            for pp in PROPS:
                if n == f"{pp}_ullage":
                    rows.append(("propellant load", f"{self.design.loads[pp]:.3f} kg"))
            if n == "chamber":
                rows += [("thrust", f"{self.design.thrust/LBF:.1f} lbf"),
                         ("mixture ratio", f"{self.design.mixture_ratio:.4f}")]
            return ("State at design point (T-0)", rows)
        r = self.blowdown
        if n == "copv":
            rows += [("gas mass", f"{r['m_copv'][i]:.4f} kg"), ("gas temperature", f"{r['T_copv'][i]:.1f} K")]
        for pp in PROPS:
            if n == f"{pp}_ullage":
                rows += [("liquid remaining", f"{r[f'm_liquid:{pp}'][i]:.3f} kg"),
                         ("ullage gas", f"{r[f'm_ullage:{pp}'][i]*1e3:.2f} g at {r[f'T_ullage:{pp}'][i]:.1f} K"),
                         ("ullage volume", f"{r[f'V_ullage:{pp}'][i]*1e3:.3f} L")]
        if n == "chamber":
            rows += [("thrust", f"{r['thrust'][i]/LBF:.1f} lbf"), ("mixture ratio", f"{r['mixture_ratio'][i]:.4f}")]
        return (f"State at t = {r.t[i]:.2f} s", rows)
