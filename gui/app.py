"""
Tkinter front end for the system model.

Edits the most-used inputs on top of config.specs.default_config(); everything
else (line routing, valve Cv, injector, ...) still lives in config/specs.py.
Model runs happen on a worker thread so the window stays responsive.

"Test stand" mode runs the planned hotfire tests (model/stand.py) for the engine
chosen in the Engine on stand list, and can write the test-prediction PDF.

Tabs: design point, engine performance (detailed CEA), blowdown plots/summary,
flight trajectory. "Open P&ID viewer" shows the nodal network interactively
(gui/pid_view.py).
"""

import queue
import threading
import tkinter as tk
import traceback
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from typing import Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk  # pyright: ignore[reportPrivateImportUsage]

from config.engines import ENGINES
from config.specs import FT, INCH, LBF, LBM, P_ATM, PSI, default_config
from config.stand import TESTS, StandSpec, psig, stand_config, to_psig
from flight.trajectory import FlightResult, fly_blowdown
from gui.pid_view import PIDWindow
from model.blowdown import BlowdownResult, run_blowdown
from model.design import DesignResult, solve_design
from model.stand import StandSystem, run_hotfire, stats
from model.system import PROPS, PropulsionSystem
from output.performance_report import (cea_sweep_figure, engine_point_summary, flight_figure, flight_summary,
                                       save_flight_csv)
from output.report import blowdown_figure, blowdown_summary, design_summary, plot_blowdown, save_csv
from output.test_report import hotfire_figure, hotfire_summary, make_pdf, save_hotfire_csv

MONO = ("Consolas", 9)


class ModelApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("WISP System Model")
        w, h = min(1500, int(self.winfo_screenwidth() * 0.92)), min(950, int(self.winfo_screenheight() * 0.85))
        self.geometry(f"{w}x{h}+20+20")
        self.minsize(min(1100, w), min(650, h))
        self.results = queue.Queue()
        self.design = None
        self.blowdown = None
        self.flight = None
        self.hotfire = None         # list of HotfireResult from the last stand run
        self.engine_text = ""
        self.text_out = ""
        self.canvas = None
        self.pid = None
        self._busy = False

        self._build_inputs()
        self._build_outputs()
        self.load_defaults()

    # ------------------------------------------------------------------ layout
    def _build_inputs(self):
        side = ttk.Frame(self, padding=10)
        side.pack(side="left", fill="y")
        self.vars = {}

        def group(title):
            f = ttk.LabelFrame(side, text=title, padding=(8, 4))
            f.pack(fill="x", pady=(0, 8))
            f.columnconfigure(1, weight=1)
            return f

        def field(frame, key, label, row):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            v = tk.StringVar()
            e = ttk.Entry(frame, textvariable=v, width=10, justify="right")
            e.grid(row=row, column=1, sticky="e", pady=2)
            self.vars[key] = v
            return e

        g = group("Engine")
        field(g, "thrust", "Thrust [lbf]", 0)
        self.size_mode = tk.StringVar(value="pc")
        ttk.Radiobutton(g, text="Chamber pressure [psia]", variable=self.size_mode, value="pc",
                        command=self._sync_modes).grid(row=1, column=0, sticky="w")
        self.e_pc = field(g, "pc", "", 1)
        ttk.Radiobutton(g, text="Throat diameter [in]", variable=self.size_mode, value="throat",
                        command=self._sync_modes).grid(row=2, column=0, sticky="w")
        self.e_throat = field(g, "throat", "", 2)
        field(g, "eta_cstar", "c* efficiency [-]", 3)

        g = group("Pressurant")
        field(g, "copv_p", "COPV fill [psia]", 0)
        field(g, "copv_v", "COPV volume [L]", 1)
        field(g, "copv_t", "COPV temperature [K]", 2)
        self.fixed_set = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="Fixed reg. setpoint [psia]", variable=self.fixed_set,
                        command=self._sync_modes).grid(row=3, column=0, sticky="w")
        self.e_set = field(g, "setpoint", "", 3)

        g = group("Propellant loads")
        field(g, "burn_time", "Burn time for loads [s]", 0)
        field(g, "margin", "Load margin [%]", 1)
        field(g, "ullage", "Initial ullage [%]", 2)
        field(g, "ullage_t", "Initial ullage temp [K]", 3)

        g = group("Vehicle (flight sim)")
        field(g, "dry_mass", "Dry mass [lbm]", 0)
        field(g, "diameter", "Diameter [in]", 1)

        g = group("Configuration")
        self.config_mode = tk.StringVar(value="flight")
        ttk.Radiobutton(g, text="Flight vehicle", variable=self.config_mode, value="flight",
                        command=self._sync_modes).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(g, text="Test stand", variable=self.config_mode, value="stand",
                        command=self._sync_modes).grid(row=1, column=0, sticky="w")
        ttk.Label(g, text="Engine on stand").grid(row=2, column=0, sticky="w", pady=2)
        self.engine_name = tk.StringVar(value="Flamingo-2")
        self.e_engine = ttk.Combobox(g, textvariable=self.engine_name, values=list(ENGINES), width=11,
                                     state="readonly")
        self.e_engine.grid(row=2, column=1, sticky="e", pady=2)
        self.e_stand_set = field(g, "stand_set", "Regulator [psig]", 3)

        b = ttk.Frame(side)
        b.pack(fill="x", pady=(4, 0))
        self.btn_design = ttk.Button(b, text="Run design point", command=lambda: self.run(False))
        self.btn_design.pack(fill="x", pady=2)
        self.btn_full = ttk.Button(b, text="Run design + blowdown", command=lambda: self.run(True))
        self.btn_full.pack(fill="x", pady=2)
        self.btn_hotfire = ttk.Button(b, text="Run hotfire tests", command=self.run_hotfire_tests)
        self.btn_hotfire.pack(fill="x", pady=2)
        self.btn_pdf = ttk.Button(b, text="Create test PDF...", command=self.save_pdf, state="disabled")
        self.btn_pdf.pack(fill="x", pady=2)
        self.btn_save = ttk.Button(b, text="Save outputs...", command=self.save, state="disabled")
        self.btn_save.pack(fill="x", pady=2)
        ttk.Button(b, text="Reset to config defaults", command=self.load_defaults).pack(fill="x", pady=2)

        self.progress = ttk.Progressbar(side, mode="indeterminate")
        self.progress.pack(fill="x", pady=(10, 2))
        self.status = tk.StringVar(value="Ready")
        ttk.Label(side, textvariable=self.status, wraplength=240, foreground="#52514e").pack(fill="x")
        ttk.Label(side, text="Other specs (lines, valves, injector):\nconfig/specs.py",
                  foreground="#52514e").pack(side="bottom", anchor="w")

    def _build_outputs(self):
        main = ttk.Frame(self, padding=(0, 10, 10, 10))
        main.pack(side="left", fill="both", expand=True)

        strip = ttk.Frame(main)
        strip.pack(fill="x", pady=(0, 8))
        self.metrics = {}
        for i, (key, label) in enumerate([("thrust", "Thrust"), ("pc", "Chamber pressure"), ("mr", "Mixture ratio"),
                                          ("setpoint", "Reg. setpoint"), ("lox_ullage", "LOX ullage"),
                                          ("ipa_ullage", "IPA ullage"), ("burn", "Burn end"),
                                          ("apogee", "Apogee")]):
            cell = ttk.Frame(strip, padding=(10, 4))
            cell.grid(row=0, column=i, sticky="w")
            ttk.Label(cell, text=label, foreground="#52514e").pack(anchor="w")
            v = tk.StringVar(value="-")
            ttk.Label(cell, textvariable=v, font=("Segoe UI", 13, "bold")).pack(anchor="w")
            self.metrics[key] = v
        strip.columnconfigure(99, weight=1)
        ttk.Button(strip, text="Open P&ID viewer", command=self.open_pid).grid(row=0, column=100, sticky="e",
                                                                               padx=(10, 0))

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True)
        self.txt_design = self._text_tab("Design point")
        self._build_engine_tab()
        self.plot_frame = self._plot_tab("Blowdown plots", "Run design + blowdown to see the time history.")
        self.txt_blowdown = self._text_tab("Blowdown summary")
        self.flight_frame = self._plot_tab("Flight", "Run design + blowdown (flight vehicle) to fly the "
                                                     "blowdown thrust curve.")
        self.hotfire_frame = self._plot_tab("Hotfire plots", "Choose Test stand and an engine, then Run hotfire tests.")
        self.txt_hotfire = self._text_tab("Hotfire summary")

    def _plot_tab(self, title, hint):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        ttk.Label(frame, text=hint, foreground="#52514e").pack(pady=40)
        return frame

    def _build_engine_tab(self):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text="Engine (CEA)")
        bar = ttk.Frame(frame, padding=(0, 4))
        bar.pack(side="top", fill="x")
        self.btn_sweep = ttk.Button(bar, text="Plot CEA sweeps (T_comb, Isp vs MR)", command=self.run_sweeps,
                                    state="disabled")
        self.btn_sweep.pack(side="left")
        ttk.Label(bar, text="  ~5 s of CEA calls; needs rocketcea", foreground="#52514e").pack(side="left")
        pane = ttk.PanedWindow(frame, orient="vertical")
        pane.pack(fill="both", expand=True)
        tf = ttk.Frame(pane)
        self.txt_engine = tk.Text(tf, font=MONO, wrap="none", state="disabled", height=14)
        ys = ttk.Scrollbar(tf, orient="vertical", command=self.txt_engine.yview)
        self.txt_engine.configure(yscrollcommand=ys.set)
        self.txt_engine.pack(side="left", fill="both", expand=True)
        ys.pack(side="left", fill="y")
        pane.add(tf, weight=1)
        self.sweep_frame = ttk.Frame(pane)
        pane.add(self.sweep_frame, weight=2)

    def _text_tab(self, title):
        frame = ttk.Frame(self.tabs)
        txt = tk.Text(frame, font=MONO, wrap="none", state="disabled")
        ys = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        txt.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.tabs.add(frame, text=title)
        return txt

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    # ------------------------------------------------------------------ inputs
    def load_defaults(self):
        c = default_config()
        e = c.engine
        vals = {"thrust": e.thrust / LBF, "pc": (e.chamber_pressure or 500 * PSI + P_ATM) / PSI,
                "throat": (e.throat_diameter or 1.31 * INCH) / INCH, "eta_cstar": e.eta_cstar,
                "copv_p": c.copv.pressure / PSI, "copv_v": c.copv.volume * 1e3, "copv_t": c.copv.temperature,
                "setpoint": (c.press.regulator_setpoint or 747 * PSI) / PSI,
                "burn_time": c.ops.burn_time, "margin": c.ops.load_margin * 100,
                "ullage": c.ops.initial_ullage_fraction * 100, "ullage_t": c.lox_tank.ullage_temperature,
                "stand_set": to_psig(StandSpec().regulator_setpoint),
                "dry_mass": c.vehicle.dry_mass / LBM, "diameter": c.vehicle.diameter / INCH}
        for k, v in vals.items():
            self.vars[k].set(f"{v:g}")
        self.size_mode.set("pc" if e.chamber_pressure is not None else "throat")
        self.fixed_set.set(c.press.regulator_setpoint is not None)
        self.config_mode.set("flight")
        self.engine_name.set("Flamingo-2")
        self._sync_modes()

    def _sync_modes(self):
        self.e_pc.configure(state="normal" if self.size_mode.get() == "pc" else "disabled")
        self.e_throat.configure(state="normal" if self.size_mode.get() == "throat" else "disabled")
        self.e_set.configure(state="normal" if self.fixed_set.get() else "disabled")
        stand = self.config_mode.get() == "stand"
        self.e_engine.configure(state="readonly" if stand else "disabled")
        self.e_stand_set.configure(state="normal" if stand else "disabled")
        if not self._busy:
            self._enable_run()

    def _enable_run(self):
        """Run buttons available in the current configuration."""
        stand = self.config_mode.get() == "stand"
        for btn in (self.btn_design, self.btn_full):
            btn.configure(state="disabled" if stand else "normal")
        self.btn_hotfire.configure(state="normal" if stand else "disabled")
        self.btn_pdf.configure(state="normal" if self.hotfire else "disabled")
        self.btn_save.configure(state="normal" if self.text_out else "disabled")

    def _num(self, key, label, lo=None, hi=None):
        try:
            x = float(self.vars[key].get())
        except ValueError:
            raise ValueError(f"{label}: not a number")
        if (lo is not None and x <= lo) or (hi is not None and x >= hi):
            raise ValueError(f"{label}: must be between {lo} and {hi}")
        return x

    def build_config(self):
        c = default_config()
        c.engine.thrust = self._num("thrust", "Thrust", 0) * LBF
        if self.size_mode.get() == "pc":
            c.engine.chamber_pressure, c.engine.throat_diameter = self._num("pc", "Chamber pressure", 15) * PSI, None
        else:
            c.engine.chamber_pressure, c.engine.throat_diameter = None, self._num("throat", "Throat", 0) * INCH
        c.engine.eta_cstar = self._num("eta_cstar", "c* efficiency", 0, 1.0001)
        c.copv.pressure = self._num("copv_p", "COPV fill", 0) * PSI
        c.copv.volume = self._num("copv_v", "COPV volume", 0) * 1e-3
        c.copv.temperature = self._num("copv_t", "COPV temperature", 0)
        c.press.regulator_setpoint = self._num("setpoint", "Setpoint", 0) * PSI if self.fixed_set.get() else None
        c.ops.burn_time = self._num("burn_time", "Burn time", 0)
        c.ops.load_margin = self._num("margin", "Load margin", -100) / 100
        c.ops.initial_ullage_fraction = self._num("ullage", "Initial ullage", 0, 100) / 100
        for p in PROPS:
            getattr(c, f"{p}_tank").ullage_temperature = self._num("ullage_t", "Ullage temperature", 0)
        c.vehicle.dry_mass = self._num("dry_mass", "Dry mass", 0) * LBM
        c.vehicle.diameter = self._num("diameter", "Vehicle diameter", 0) * INCH
        return c

    # ------------------------------------------------------------------ run
    def run(self, with_blowdown):
        if self._busy:
            return
        try:
            cfg = self.build_config()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        self._busy = True
        self._disable_run()
        self.progress.start(12)
        self.status.set("Solving design point..." + (" then blowdown (~10 s)" if with_blowdown else ""))
        threading.Thread(target=self._worker, args=(cfg, with_blowdown), daemon=True).start()
        self.after(100, self._poll)

    def _disable_run(self):
        for btn in (self.btn_design, self.btn_full, self.btn_hotfire, self.btn_pdf, self.btn_save, self.btn_sweep):
            btn.configure(state="disabled")

    # ------------------------------------------------------------------ test stand
    def stand_inputs(self):
        engine = ENGINES[self.engine_name.get()]
        if not engine.has_data:
            raise ValueError(f"{engine.name} is a placeholder with no engine data yet (config/engines.py)")
        return engine, replace(StandSpec(), regulator_setpoint=psig(self._num("stand_set", "Regulator", 0)))

    def run_hotfire_tests(self):
        if self._busy:
            return
        try:
            engine, spec = self.stand_inputs()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        self._start_job("Running hotfire tests (~20 s)...",
                        lambda: ("hotfire", [run_hotfire(engine, t, spec) for t in TESTS]))

    def save_pdf(self):
        if self._busy or not self.hotfire:
            return
        res = self.hotfire
        path = filedialog.asksaveasfilename(title="Save test PDF", defaultextension=".pdf",
                                            filetypes=[("PDF", "*.pdf")],
                                            initialfile=f"{res[0].engine.name}_hotfire_predictions.pdf")
        if path:
            self._start_job("Building PDF with sensitivity runs (~1 min)...",
                            lambda: ("pdf", make_pdf(path, res, res[0].engine, res[0].cfg.stand)))

    def _start_job(self, text, fn):
        self._busy = True
        self._disable_run()
        self.progress.start(12)
        self.status.set(text)

        def work():
            try:
                self.results.put(fn())
            except Exception as exc:     # report any model failure in the GUI
                self.results.put(("job_error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()
        self.after(100, self._poll_job)

    def _poll_job(self):
        try:
            msg = self.results.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_job)
            return
        self.progress.stop()
        self._busy = False
        if msg[0] == "hotfire":
            self._show_hotfire(msg[1])
        elif msg[0] == "pdf":
            self.status.set(f"Saved {msg[1]}")
        else:
            self.status.set("Run failed")
            messagebox.showerror("Model error", f"{msg[1]}\n\n{msg[2][-1500:]}")
        self._enable_run()
        if self.design is not None:
            self.btn_sweep.configure(state="normal")

    def _show_hotfire(self, results):
        self.hotfire = results
        self.text_out = hotfire_summary(results)
        self._set_text(self.txt_hotfire, self.text_out)
        for child in self.hotfire_frame.winfo_children():
            child.destroy()
        book = ttk.Notebook(self.hotfire_frame)
        book.pack(fill="both", expand=True)
        for r in results:
            frame = ttk.Frame(book)
            book.add(frame, text=f"{r.test.name} ({r.test.burn_time:g} s)" + (" - IPA depleted" if r.depleted else ""))
            self._embed_figure(frame, hotfire_figure(r, figsize=(6, 5)))
        r = results[-1]
        s = stats(r)
        m = self.metrics
        m["thrust"].set(f"{s['f_mean'] / LBF:.0f} lbf")
        m["pc"].set(f"{to_psig(s['pc_settled']):.0f} psig")
        m["mr"].set(f"{s['of']:.2f} total")
        m["setpoint"].set(f"{to_psig(r.cfg.stand.regulator_setpoint):.0f} psig")
        for p in PROPS:
            m[f"{p}_ullage"].set(f"{to_psig(s[f'{p}_tank']):.0f} psig")
        m["burn"].set(f"{s['burn_done']:.2f} s")
        m["apogee"].set("-")
        self.tabs.select(self.hotfire_frame)
        n = sum(len(r.warnings) for r in results)
        self.status.set(f"Done - {n} warning(s), see Hotfire summary. Headline values: {r.test.name}")
        self._refresh_pid()

    def _worker(self, cfg, with_blowdown):
        try:
            design = solve_design(cfg, verbose=False)
            try:
                from physics.engine_performance import design_engine_point
                eng = engine_point_summary(design_engine_point(design), design)
            except ImportError as exc:
                eng = f"Detailed CEA output unavailable: {exc}"
            res = run_blowdown(design) if with_blowdown else None
            fl = fly_blowdown(res) if res is not None and not cfg.ops.include_venturis else None
            self.results.put(("ok", design, res, fl, eng))
        except Exception as exc:     # report any model failure in the GUI
            self.results.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))

    def _poll(self):
        try:
            msg = self.results.get_nowait()
        except queue.Empty:
            self.after(100, self._poll)
            return
        self.progress.stop()
        self.progress["value"] = 0
        self._busy = False
        self._enable_run()
        if msg[0] == "error":
            if self.design is not None:
                self.btn_sweep.configure(state="normal")
            self.status.set("Run failed")
            messagebox.showerror("Model error", f"{msg[1]}\n\n{msg[2][-1500:]}")
            return
        _, self.design, self.blowdown, self.flight, self.engine_text = msg
        self.hotfire = None
        self._enable_run()
        self._show(self.design, self.blowdown, self.flight)
        self.btn_sweep.configure(state="normal")
        self._refresh_pid()

    def _show(self, d: DesignResult, r: Optional[BlowdownResult], fl: Optional[FlightResult]):
        text = design_summary(d)
        self._set_text(self.txt_design, text)
        self._set_text(self.txt_engine, self.engine_text)
        text += "\n\n" + self.engine_text
        m = self.metrics
        m["thrust"].set(f"{d.thrust / LBF:.1f} lbf")
        m["pc"].set(f"{d.chamber_pressure / PSI:.1f} psia")
        m["mr"].set(f"{d.mixture_ratio:.3f}")
        m["setpoint"].set(f"{d.regulator_setpoint / PSI:.1f} psia")
        for p in PROPS:
            m[f"{p}_ullage"].set(f"{d.ullage_pressure[p] / PSI:.1f} psia")
        if r is not None:
            bd = blowdown_summary(r)
            self._set_text(self.txt_blowdown, bd)
            text += "\n\n" + bd
            m["burn"].set(f"{r.t[-1]:.2f} s")
            # small initial size: the canvas then expands to fill the tab (constrained layout reflows)
            self.canvas = self._embed_figure(self.plot_frame, blowdown_figure(r, figsize=(6, 5)))
            self.tabs.select(self.plot_frame)
        else:
            m["burn"].set("-")
            self.tabs.select(0)
        if fl is not None:
            fs = flight_summary(fl)
            text += "\n\n" + fs
            m["apogee"].set(f"{fl.apogee/FT:,.0f} ft")
            self._embed_figure(self.flight_frame, flight_figure(fl), header=fs)
        else:
            m["apogee"].set("-")
            for child in self.flight_frame.winfo_children():
                child.destroy()
            why = ("Flight sim is skipped for the test-stand configuration." if d.cfg.ops.include_venturis
                   else "Run design + blowdown to fly the blowdown thrust curve.")
            ttk.Label(self.flight_frame, text=why, foreground="#52514e").pack(pady=40)
        self.text_out = text
        self.btn_save.configure(state="normal")
        n_warn = len(d.warnings)
        self.status.set("Done" + (f" - {n_warn} warning(s), see design point tab" if n_warn else ""))

    def _embed_figure(self, frame, fig, header=None):
        for child in frame.winfo_children():
            child.destroy()
        if header:
            txt = tk.Text(frame, font=MONO, wrap="none", height=header.count("\n") + 1)
            txt.insert("1.0", header)
            txt.configure(state="disabled")
            txt.pack(side="top", fill="x")
        canvas = FigureCanvasTkAgg(fig, master=frame)
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        return canvas

    # ------------------------------------------------------------------ CEA sweeps
    def run_sweeps(self):
        if self._busy or self.design is None:
            return
        self._busy = True
        self.btn_sweep.configure(state="disabled")
        self.progress.start(12)
        self.status.set("Running CEA sweeps...")
        design = self.design

        def work():
            try:
                self.results.put(("sweep", cea_sweep_figure(design.cfg, design, figsize=(8, 3.5))))
            except Exception as exc:     # report in the GUI (e.g. rocketcea missing)
                self.results.put(("sweep_error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()
        self.after(100, self._poll_sweep)

    def _poll_sweep(self):
        try:
            msg = self.results.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_sweep)
            return
        self.progress.stop()
        self._busy = False
        self.btn_sweep.configure(state="normal")
        if msg[0] == "sweep":
            self._embed_figure(self.sweep_frame, msg[1])
            self.status.set("CEA sweeps done")
        else:
            self.status.set("CEA sweeps failed")
            messagebox.showerror("CEA sweeps", msg[1])

    # ------------------------------------------------------------------ P&ID
    def _pid_source(self):
        if self.config_mode.get() == "stand":
            if self.hotfire:
                r = self.hotfire[-1]
                return r.system, r.design, r, f"{r.engine.name} {r.test.name} (use the time slider)"
            engine, spec = self.stand_inputs()
            return StandSystem(stand_config(engine, spec), None, engine.throat_area()), None, None, \
                "Test stand (not solved yet)"
        if self.design is not None:
            src = "Showing the last run" + (" with blowdown (use the time slider)" if self.blowdown else "")
            return self.design.system, self.design, self.blowdown, src
        cfg = self.build_config()
        return PropulsionSystem(cfg, None, float("nan")), None, None, "Showing current inputs (not solved yet)"

    def open_pid(self):
        try:
            system, design, bd, src = self._pid_source()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        if self.pid is None or not self.pid.winfo_exists():
            self.pid = PIDWindow(self)
        self.pid.load(system, design, bd, src)
        self.pid.deiconify()
        self.pid.lift()

    def _refresh_pid(self):
        if self.pid is not None and self.pid.winfo_exists():
            system, design, bd, src = self._pid_source()
            self.pid.load(system, design, bd, src)

    def save(self):
        out = filedialog.askdirectory(title="Save outputs to folder",
                                      initialdir=str(Path(__file__).resolve().parents[1] / "outputs"))
        if not out:
            return
        out = Path(out)
        (out / "summary.txt").write_text(self.text_out)
        saved = ["summary.txt"]
        if self.hotfire:
            for r in self.hotfire:
                name = r.test.name.lower().replace(" ", "_")
                save_hotfire_csv(r, out / f"{name}.csv")
                hotfire_figure(r).savefig(out / f"{name}.png", dpi=150)
                saved += [f"{name}.csv", f"{name}.png"]
            self.status.set(f"Saved {', '.join(saved)} to {out}")
            return
        if self.blowdown is not None:
            plot_blowdown(self.blowdown, out / "blowdown.png")
            save_csv(self.blowdown, out / "blowdown.csv")
            saved += ["blowdown.png", "blowdown.csv"]
        if self.flight is not None:
            flight_figure(self.flight, figsize=(12, 10)).savefig(out / "flight.png", dpi=150)
            save_flight_csv(self.flight, out / "flight.csv")
            saved += ["flight.png", "flight.csv"]
        self.status.set(f"Saved {', '.join(saved)} to {out}")


def main():
    ModelApp().mainloop()


if __name__ == "__main__":
    main()
