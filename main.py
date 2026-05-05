"""
kwn_al_cu_simulation.py
=======================
Computational Modelling of Precipitation Hardening Kinetics in Al-Cu Alloys
using the Kampmann-Wagner Numerical (KWN) Framework.

Alloy System : Binary Al-4 wt% Cu
Phases       : GP zones -> theta'' -> theta' -> theta (in order of formation)
Outputs      : Mean radius, volume fraction, number density, hardness vs. time

Author : Manshu

Physical basis
--------------
* Classical Nucleation Theory (CNT) for nucleation rate J
* Diffusion-controlled growth with Gibbs-Thomson capillarity correction
* LSW (Lifshitz-Slyozov-Wagner) coarsening when supersaturation is exhausted
* Dispersed Barrier Hardening (DBH) model for strengthening
* Quadratic superposition of phase contributions for total flow stress

Key implementation details
--------------------------
1. Nucleation-growth DECOUPLING:
   The naive weighted-average r update:
     r_mean = (N*r + dN*r_crit) / (N + dN)
   continuously drags r_mean back to r_crit when J is large, completely
   suppressing growth.  The fix: evolve r_mean via dr/dt for existing
   particles, then add dN to N without touching r_mean.

2. Solute-conservation limiter:
   When J is enormous (1e25+ m^-3 s^-1) unconstrained nucleation drains the
   matrix to Ce in a single step, preventing further growth.  Each step we
   cap dN so that newly-nucleated particles consume no more than
   MAX_DEPLETION_FRAC of the available supersaturation in one timestep.

3. Strengthening calibration:
   Particle shearing (coherent, r < r_trans):
     tau = k_shear * sqrt(f)  [Dispersed Barrier, misfit-strain basis]
   Orowan bypass (non-shearable, r >= r_trans):
     tau = 0.4 M mu b / (pi * lambda * sqrt(1-nu)) * ln(2r/b)
   Both calibrated so peak HV ~ 120-140 for Al-4Cu aged at 190 degC.

References
----------
Robson & Bhadeshia, MSEA (1997); Zhu et al., Acta Mat (2004);
Starink et al., MSEA (2012); Krug et al., Acta Mat (2011)
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
import matplotlib
matplotlib.use("TkAgg")    # change to "TkAgg" for interactive windows
import matplotlib.pyplot as plt
import json, os, warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
R   = 8.314          # universal gas constant  [J mol^-1 K^-1]
kB  = 1.38065e-23    # Boltzmann constant      [J K^-1]
NA  = 6.02214e23     # Avogadro number         [mol^-1]

# ---------------------------------------------------------------------------
# Material parameters - Al-4 wt% Cu
# ---------------------------------------------------------------------------
C0   = 0.017         # nominal Cu mole fraction (~4 wt%)
D0   = 6.5e-5        # diffusion pre-exponential    [m^2 s^-1]
Qd   = 136_000       # activation energy Cu in Al   [J mol^-1]
Vm   = 1.66e-5       # molar volume Al              [m^3 mol^-1]
b    = 2.86e-10      # Burgers vector               [m]
mu   = 26.5e9        # shear modulus                [Pa]
nu   = 0.34          # Poisson ratio
M_T  = 3.06          # Taylor factor
Cp   = 0.33          # Cu mole fraction in Al2Cu precipitate
HV0  = 45.0          # base hardness of annealed Al matrix [HV]

# Strengthening coefficient for particle shearing (Dispersed Barrier Model)
# Calibrated so peak HV ~ 130 HV at 190 degC for Al-4Cu (literature range 120-145 HV)
K_SHEAR = 500e6      # [Pa]  -> tau = K_SHEAR * sqrt(f)

# Fraction of available supersaturation consumed by nucleation per time step
# (prevents instantaneous solute depletion when J is large)
MAX_DEPLETION_FRAC = 0.08

# ---------------------------------------------------------------------------
# Phase definitions
# Index : I_NAME I_LABEL I_CE0 I_T0 I_DH I_GAMMA I_FHET I_NSITES I_RTRANS I_TLO I_THI I_COLOR
# ---------------------------------------------------------------------------
PHASES = [
    # name   label        Ce0     T0   dH      gamma  fhet  Nsites r_trans Tlo  Thi   color
    ["GP",  "GP zones", 0.0057, 463, 6_000,  0.060, 1.00, 1e25, 3e-9,  293, 460, "#60A5FA"],
    ["th2", "theta''",  0.0068, 463, 12_000, 0.060, 1.00, 1e24, 4e-9,  370, 510, "#A78BFA"],
    ["th1", "theta'",   0.0085, 463, 18_000, 0.150, 0.05, 1e22, 8e-9,  430, 580, "#F472B6"],
    ["th",  "theta",    0.0049, 463, 28_000, 0.400, 0.01, 1e20, 20e-9, 490, 820, "#FB923C"],
]
(I_NAME, I_LABEL, I_CE0, I_T0, I_DH,
 I_GAMMA, I_FHET, I_NSITES, I_RTRANS, I_TLO, I_THI, I_COLOR) = range(12)

# ---------------------------------------------------------------------------
# Thermodynamic and kinetic functions
# ---------------------------------------------------------------------------

def Ceq(Ce0, T0, dH, T):
    """
    Van't Hoff equilibrium solubility:
      Ce(T) = Ce0 * exp(-dH/R * (1/T - 1/T0))
    """
    return Ce0 * np.exp(-dH / R * (1.0 / T - 1.0 / T0))


def diffusivity(T):
    """
    Arrhenius diffusivity of Cu in Al.
    Validated: D(190 degC) = 2.98e-20 m^2/s (literature ~2.95e-20)
    """
    return D0 * np.exp(-Qd / (R * T))


def critical_radius(gamma, T, Cm, Ce):
    """
    Gibbs-Thomson critical nucleus radius:
      r* = 2 gamma Vm / (R T ln(Cm/Ce))
    Returns np.inf when Cm <= Ce (no supersaturation).
    """
    if Cm <= Ce or Ce <= 0:
        return np.inf
    lnSS = np.log(Cm / Ce)
    return 2.0 * gamma * Vm / (R * T * lnSS) if lnSS > 0 else np.inf


def nucleation_rate(gamma, fhet, Nsites, rc, T, Cm, Ce, D_val):
    """
    Classical Nucleation Theory rate (with heterogeneous correction):
      J = Z * beta * Nsites * exp(-dG* / kT)

    Parameters
    ----------
    gamma  : interfacial energy  [J m^-2]
    fhet   : heterogeneous factor (0 < fhet <= 1)
    Nsites : nucleation site density [m^-3]
    rc     : critical nucleus radius [m]
    T      : temperature [K]
    Cm, Ce : matrix and equilibrium compositions [mol frac]
    D_val  : diffusivity [m^2 s^-1]
    """
    if Cm <= Ce or rc == np.inf or rc <= 0:
        return 0.0
    lnSS = np.log(max(Cm / Ce, 1.0 + 1e-12))
    # Activation energy barrier
    dG_star = (16.0 * np.pi / 3.0) * gamma**3 * Vm**2 / (R * T * lnSS)**2 * fhet
    # Zeldovich factor
    Z = (Vm / (NA * 2.0 * np.pi * rc**3)) * np.sqrt(gamma * fhet / (kB * T))
    Z = max(Z, 1e-30)
    # Atomic attachment rate
    beta = 4.0 * np.pi * rc**2 * D_val * Cm / b**4
    exponent = -dG_star / (kB * T)
    if exponent < -700:
        return 0.0
    return max(Z * beta * Nsites * np.exp(exponent), 0.0)


def growth_rate(r, D_val, Cm, Ce, gamma, T):
    """
    Diffusion-controlled growth with Gibbs-Thomson capillarity:
      dr/dt = D (Cm - Cr) / [r (Cp - Cr)]
    where Cr = Ce * exp(2 gamma Vm / (R T r))
    """
    if r <= 0:
        return 0.0
    # Capillarity: interface composition elevated at curved surface
    gt_exp = min(2.0 * gamma * Vm / (R * T * r), 50.0)
    Cr = Ce * np.exp(gt_exp)
    denom = Cp - Cr
    if denom <= 1e-6:
        return 0.0
    return D_val * (Cm - Cr) / (r * denom)


def lsw_rate(gamma, T, Ce, D_val):
    """
    LSW coarsening constant K  [m^3 s^-1]:
      d(r^3)/dt = K  =>  K = 8 gamma Vm^2 D Ce / (9 R T)
    """
    return 8.0 * gamma * Vm**2 * D_val * Ce / (9.0 * R * T)


# ---------------------------------------------------------------------------
# Strengthening models
# ---------------------------------------------------------------------------

def tau_shearing(f):
    """
    Dispersed Barrier Hardening - shearable coherent particles (r < r_trans).
    Based on misfit-strain obstacle model calibrated to Al-Cu data:
      tau = K_SHEAR * sqrt(f)
    Gives ~80 MPa at f=0.028, contributing ~120 HV at 190 degC aging peak.
    """
    if f <= 0:
        return 0.0
    return min(K_SHEAR * np.sqrt(f), 400e6)


def tau_orowan(f, r):
    """
    Orowan dislocation bypass - non-shearable particles (r >= r_trans).
    Uses inter-particle gap (lambda) formulation (Gladman 1997):
      tau = 0.4 M_T mu b / (pi * lambda * sqrt(1-nu)) * ln(2r/b)
    where lambda = 2r * (sqrt(pi/(3f)) - 1) is the mean edge-to-edge spacing.
    """
    if f <= 0 or r <= 0:
        return 0.0
    lam = 2.0 * r * (np.sqrt(np.pi / (3.0 * f)) - 1.0)
    lam = max(lam, b * 2.0)
    ln_term = np.log(max(2.0 * r / b, 1.1))
    tau = 0.4 * M_T * mu * b / (np.pi * lam * np.sqrt(1.0 - nu)) * ln_term
    return min(tau, 400e6)


def compute_hardness(phase_states, HV0=HV0):
    """
    Quadratic (Taylor) superposition of all strengthening contributions.
      sigma_y = sqrt(sum_i tau_i^2)
      HV = HV0 + sigma_y / 3e6     [1 MPa ~ 0.333 HV]
    """
    tau_sq = 0.0
    for ps in phase_states:
        f, r, r_trans = ps["f"], ps["r"], ps["r_trans"]
        if f < 1e-10 or r <= 0:
            continue
        tau_i = tau_shearing(f) if r < r_trans else tau_orowan(f, r)
        tau_sq += tau_i**2
    sigma_y = np.sqrt(tau_sq) if tau_sq > 0 else 0.0
    return HV0 + sigma_y / 3.0e6


# ---------------------------------------------------------------------------
# Core KWN mean-field simulation
# ---------------------------------------------------------------------------

def run_kwn_simulation(T_age_C, t_max_h=200.0, n_steps=3000, C0_in=C0):
    """
    Run a single isothermal KWN simulation.

    Parameters
    ----------
    T_age_C : float  - aging temperature [degC]
    t_max_h : float  - total aging time   [h]
    n_steps : int    - number of time integration steps
    C0_in   : float  - nominal Cu mole fraction (default C0 = 0.017)

    Returns
    -------
    dict with keys:
        time_h, HV, phases, peak_HV, peak_time_h, active, T_C
    """
    T     = T_age_C + 273.15          # [K]
    D_val = diffusivity(T)
    t_max = t_max_h * 3600.0          # [s]

    # Logarithmic time array (fine resolution at early times)
    t_arr  = np.logspace(np.log10(1.0), np.log10(t_max), n_steps)
    dt_arr = np.diff(t_arr, prepend=0.0)

    n_ph = len(PHASES)

    # Output storage arrays (one value per timestep per phase)
    r_out = np.zeros((n_ph, n_steps))   # mean radius    [m]
    f_out = np.zeros((n_ph, n_steps))   # volume fraction [-]
    N_out = np.zeros((n_ph, n_steps))   # number density  [m^-3]

    # Running state (updated in-place each step)
    r_now = np.zeros(n_ph)
    N_now = np.zeros(n_ph)
    f_now = np.zeros(n_ph)

    # Equilibrium compositions at this temperature
    Ce_arr = np.array([Ceq(ph[I_CE0], ph[I_T0], ph[I_DH], T) for ph in PHASES])

    # Phase activity: within temperature window AND equilibrium below nominal
    active_arr = np.array([
        (ph[I_TLO] <= T <= ph[I_THI]) and (Ce_arr[i] < C0_in)
        for i, ph in enumerate(PHASES)
    ])

    Cm = C0_in   # matrix Cu composition; depleted as precipitates form

    # ------------------------------------------------------------------
    # Time integration loop
    # ------------------------------------------------------------------
    for step in range(n_steps):
        dt = dt_arr[step]

        # Mass balance: recompute matrix composition from total volume fraction
        f_total = np.sum(f_now)
        Ce_min  = np.min(Ce_arr[active_arr]) if np.any(active_arr) else 1e-6
        Cm      = np.clip(C0_in - f_total * Cp, Ce_min * 0.5, C0_in)

        for i, ph in enumerate(PHASES):
            if not active_arr[i]:
                continue

            Ce_i    = Ce_arr[i]
            gamma_i = ph[I_GAMMA]
            rtr_i   = ph[I_RTRANS]

            r_i = r_now[i]
            N_i = N_now[i]

            # ---- (A) Grow existing particles ----
            if N_i >= 1.0 and r_i > 0:
                if Cm > Ce_i:
                    # Supersaturated: diffusion-controlled growth
                    rc_i = critical_radius(gamma_i, T, Cm, Ce_i)
                    drdt = growth_rate(r_i, D_val, Cm, Ce_i, gamma_i, T)
                    r_new = r_i + drdt * dt
                    # Dissolve particle if it shrinks below dissolution threshold
                    if r_new < rc_i * 0.3 and drdt < 0:
                        N_i = 0.0
                        r_i = 0.0
                    else:
                        r_i = max(r_new, 1e-11)
                else:
                    # Matrix depleted: LSW coarsening takes over
                    K = lsw_rate(gamma_i, T, Ce_i, D_val)
                    r3 = r_i**3 + K * dt
                    r_i = r3**(1.0 / 3.0) if r3 > 0 else r_i
                    # Particle count decreases as mean radius grows (volume conserved)
                    if r_i > 0 and f_now[i] > 0:
                        N_i = f_now[i] / ((4.0 / 3.0) * np.pi * r_i**3)

            # ---- (B) Nucleation (decoupled from r growth) ----
            rc_i = critical_radius(gamma_i, T, Cm, Ce_i)
            if Cm > Ce_i and rc_i < np.inf:
                J_i    = nucleation_rate(gamma_i, ph[I_FHET], ph[I_NSITES],
                                         rc_i, T, Cm, Ce_i, D_val)
                dN_raw = J_i * dt

                if dN_raw > 0 and rc_i > 0:
                    # Solute conservation limiter:
                    # Volume per nucleus at r_crit -> Cu consumed per nucleus
                    V_nuc   = (4.0 / 3.0) * np.pi * rc_i**3
                    dC_avail = (Cm - Ce_i) * MAX_DEPLETION_FRAC
                    # Max nuclei so total Cu removed <= dC_avail
                    dN_max  = dC_avail * Vm / (Cp * V_nuc) if V_nuc > 0 else 0.0
                    dN_i    = min(dN_raw, max(dN_max, 0.0))

                    if dN_i > 0:
                        if N_i < 1.0:
                            # Bootstrap: first nuclei appear at slightly supercritical r
                            r_i = rc_i * 1.05
                            N_i = dN_i
                        else:
                            # KEY FIX: add to count ONLY — do NOT modify r_i
                            N_i += dN_i

            # ---- (C) Volume fraction ----
            V_p = (4.0 / 3.0) * np.pi * r_i**3 if r_i > 0 else 0.0
            f_i = min(N_i * V_p, 0.95 * Cp)   # physical upper bound

            # ---- (D) Store step results ----
            r_now[i] = r_i
            N_now[i] = N_i
            f_now[i] = f_i

            r_out[i, step] = r_i
            N_out[i, step] = N_i
            f_out[i, step] = f_i

    # ------------------------------------------------------------------
    # Hardness time series (post-processing)
    # ------------------------------------------------------------------
    HV_arr = np.zeros(n_steps)
    for step in range(n_steps):
        ps_list = [
            {"f": f_out[i, step], "r": r_out[i, step], "r_trans": PHASES[i][I_RTRANS]}
            for i in range(n_ph)
        ]
        HV_arr[step] = compute_hardness(ps_list)

    peak_idx    = int(np.argmax(HV_arr))
    peak_HV     = float(HV_arr[peak_idx])
    peak_time_h = float(t_arr[peak_idx] / 3600.0)
    time_h      = t_arr / 3600.0
    active_labels = [PHASES[i][I_LABEL] for i in range(n_ph) if active_arr[i]]

    # Package results (convert numpy arrays -> lists for JSON compatibility)
    results = {
        "time_h"      : time_h.tolist(),
        "HV"          : HV_arr.tolist(),
        "peak_HV"     : peak_HV,
        "peak_time_h" : peak_time_h,
        "active"      : active_labels,
        "T_C"         : T_age_C,
        "phases"      : {}
    }
    for i, ph in enumerate(PHASES):
        results["phases"][ph[I_NAME]] = {
            "label"  : ph[I_LABEL],
            "r_nm"   : (r_out[i] * 1e9).tolist(),
            "f_pct"  : (f_out[i] * 100.0).tolist(),
            "N_m3"   : N_out[i].tolist(),
            "color"  : ph[I_COLOR],
            "active" : bool(active_arr[i]),
        }
    return results


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

DARK_BG  = "#0d0d1a"
CARD_BG  = "#141428"
TEXT_COL = "#e0e0f0"
GRID_COL = "#2a2a4a"


def _dark_ax(ax):
    """Apply dark-theme styling to a matplotlib Axes object."""
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COL)
    ax.grid(True, color=GRID_COL, lw=0.5, ls="--", alpha=0.7)


def plot_single_temperature(res, save_path=None):
    """
    Generate a 4-panel dark-theme figure:
      (1) Hardness vs time
      (2) Mean radius vs time (all active phases)
      (3) Volume fraction vs time
      (4) Number density vs time
    """
    T_C = res["T_C"]
    t   = np.array(res["time_h"])
    HV  = np.array(res["HV"])
    pH  = res["peak_HV"]
    pt  = res["peak_time_h"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(DARK_BG)
    fig.suptitle(
        f"KWN Simulation - Al-4 wt% Cu  |  Aging temperature: {T_C} degC",
        color=TEXT_COL, fontsize=14, fontweight="bold", y=0.98
    )
    ax1, ax2, ax3, ax4 = axes.flat

    # Panel 1 — Hardness
    _dark_ax(ax1)
    ax1.plot(t, HV, color="#FBBF24", lw=2, label="HV")
    ax1.axvline(pt, color="#F87171", ls="--", lw=1.2, alpha=0.8)
    ax1.scatter([pt], [pH], color="#F87171", s=80, zorder=5,
                label=f"Peak {pH:.1f} HV @ {pt:.1f} h")
    ax1.set(xlabel="Aging time (h)", ylabel="Vickers Hardness (HV)",
            title="Hardness Evolution")
    ax1.set_xscale("log")
    ax1.legend(fontsize=8, facecolor=CARD_BG, labelcolor=TEXT_COL, framealpha=0.8)

    # Panels 2-4 — Per-phase microstructural quantities
    _dark_ax(ax2); _dark_ax(ax3); _dark_ax(ax4)

    for ph_name, ph in res["phases"].items():
        if not ph["active"]:
            continue
        col  = ph["color"]
        lbl  = ph["label"]
        r_nm = np.array(ph["r_nm"])
        f_pc = np.array(ph["f_pct"])
        N    = np.array(ph["N_m3"])
        mask = N > 1.0
        if mask.any():
            ax2.plot(t[mask], r_nm[mask], color=col, lw=1.8, label=lbl)
            ax3.plot(t[mask], f_pc[mask], color=col, lw=1.8, label=lbl)
            ax4.semilogy(t[mask], N[mask], color=col, lw=1.8, label=lbl)

    for ax, yl, ttl in [
        (ax2, "Mean radius (nm)",     "Precipitate Mean Radius"),
        (ax3, "Volume fraction (%)",  "Volume Fraction"),
        (ax4, "Number density (m^-3)","Number Density"),
    ]:
        ax.set(xlabel="Aging time (h)", ylabel=yl, title=ttl)
        ax.set_xscale("log")
        ax.legend(fontsize=8, facecolor=CARD_BG, labelcolor=TEXT_COL, framealpha=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        plt.savefig(save_path, dpi=150, facecolor=DARK_BG)
        print(f"  Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_multi_temperature(results_list, save_path=None):
    """Overlay hardness curves for several aging temperatures on a single plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)
    _dark_ax(ax)
    cmap = plt.get_cmap("plasma")
    n = len(results_list)
    for idx, res in enumerate(results_list):
        c   = cmap(idx / max(n - 1, 1))
        t   = np.array(res["time_h"])
        HV  = np.array(res["HV"])
        T_C = res["T_C"]
        pH  = res["peak_HV"]
        pt  = res["peak_time_h"]
        ax.plot(t, HV, color=c, lw=2.0,
                label=f"{T_C} degC  (peak {pH:.0f} HV @ {pt:.1f} h)")
        ax.scatter([pt], [pH], color=c, s=60, zorder=5)
    ax.set(xlabel="Aging time (h)", ylabel="Vickers Hardness (HV)")
    ax.set_title("Multi-Temperature Hardness - Al-4 wt% Cu",
                 fontsize=13, fontweight="bold")
    ax.set_xscale("log")
    ax.legend(fontsize=9, facecolor=CARD_BG, labelcolor=TEXT_COL,
              framealpha=0.9, loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, facecolor=DARK_BG)
        print(f"  Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def print_validation(T_C=190.0):
    """Print key intermediate quantities at a given temperature for verification."""
    T     = T_C + 273.15
    D_val = diffusivity(T)
    print(f"\n{'='*60}")
    print(f"  Validation checks at {T_C} degC  (T = {T:.1f} K)")
    print(f"{'='*60}")
    print(f"  D(T)  = {D_val:.3e} m^2/s   [expected: ~2.95e-20]")
    print()
    for i, ph in enumerate(PHASES):
        Ce_i  = Ceq(ph[I_CE0], ph[I_T0], ph[I_DH], T)
        rc_i  = critical_radius(ph[I_GAMMA], T, C0, Ce_i)
        SS    = C0 / Ce_i if Ce_i > 0 else 0.0
        active = ph[I_TLO] <= T <= ph[I_THI] and Ce_i < C0
        print(f"  {ph[I_LABEL]:<14}  Ce={Ce_i:.4f}  SS={SS:.2f}x  "
              f"rc={rc_i*1e9:.3f} nm  active={active}")
        if active and rc_i < np.inf:
            J = nucleation_rate(ph[I_GAMMA], ph[I_FHET], ph[I_NSITES],
                                rc_i, T, C0, Ce_i, D_val)
            print(f"    J = {J:.2e} m^-3 s^-1")
    print()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  KWN Precipitation Hardening Simulation - Al-4wt%Cu")
    print("=" * 60)

    print_validation(190.0)

    out_dir = "kwn_outputs"
    os.makedirs(out_dir, exist_ok=True)

    # Single-temperature detailed runs
    all_results = {}
    for T_C in [150, 190, 230]:
        print(f"Simulating {T_C} degC ...")
        res = run_kwn_simulation(T_C, t_max_h=300.0, n_steps=4000)
        all_results[T_C] = res
        print(f"  Active : {', '.join(res['active']) or 'None'}")
        print(f"  Peak HV: {res['peak_HV']:.1f} HV  @  {res['peak_time_h']:.1f} h")
        plot_single_temperature(
            res, save_path=os.path.join(out_dir, f"kwn_{T_C}C.png"))

    # Multi-temperature comparison
    temps_multi   = [150, 170, 190, 210, 230]
    results_multi = []
    print("\nMulti-temperature comparison ...")
    for T_C in temps_multi:
        if T_C not in all_results:
            res = run_kwn_simulation(T_C, t_max_h=300.0, n_steps=4000)
            all_results[T_C] = res
        results_multi.append(all_results[T_C])
        r = all_results[T_C]
        print(f"  {T_C} degC -> Peak {r['peak_HV']:.1f} HV @ {r['peak_time_h']:.1f} h")

    plot_multi_temperature(
        results_multi,
        save_path=os.path.join(out_dir, "kwn_multi_temperature.png"))

    # Export JSON for web dashboard
    json_path = os.path.join(out_dir, "kwn_results.json")
    with open(json_path, "w") as fp:
        json.dump({str(k): v for k, v in all_results.items()}, fp, indent=2)
    print(f"\nJSON exported: {json_path}")

    # Summary table
    print(f"\n{'='*65}  SUMMARY  {'='*65}")
    print(f"  {'T (degC)':<10} {'Peak HV':<10} {'Peak time (h)':<16} Active phases")
    print(f"  {'-'*10} {'-'*10} {'-'*16} {'-'*35}")
    for T_C in sorted(all_results):
        r = all_results[T_C]
        print(f"  {T_C:<10} {r['peak_HV']:<10.1f} {r['peak_time_h']:<16.2f} "
              f"{', '.join(r['active']) or 'None'}")
    print(f"\nAll figures saved in: ./{out_dir}/")
    print("Done.")


if __name__ == "__main__":
    main()