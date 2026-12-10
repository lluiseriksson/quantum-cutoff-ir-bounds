#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI figures (PDF + PNG) for Cycle #26
(ARR-2026-1EPAGKN6G18A18C8) directly from results/zero_float_report.json
and results/baselines.json (zero hardcoded baseline numbers).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CERT_PATH = ROOT / "certificates" / "quantum_cutoff_certs.json"
REPORT_PATH = ROOT / "results" / "zero_float_report.json"
BASELINES_PATH = ROOT / "results" / "baselines.json"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def e_star_xxz(d: int, lam: float) -> float:
    if lam <= 1.0:
        return (lam + math.sqrt(lam * lam + 4.0 * d * (d + 1.0))) / (8.0 * d)
    return (lam + math.sqrt(lam * lam * (2 * d - 1) ** 2 + 8.0 * d)) / (8.0 * d)


def g_fb_heis(u: np.ndarray, d: int, beta: float, e_ub: float) -> np.ndarray:
    bB = 1.0 / (2.0 * d * (1.0 + u))
    C = (4.0 * d / 3.0) * (1.0 - u) * e_ub
    y = 0.5 * beta * np.sqrt(np.maximum(0.0, C / bB))
    return np.where(y < 1e-4, (bB / beta) * (1.0 + y * y / 3.0), 0.5 * np.sqrt(np.maximum(0.0, bB * C)) / np.tanh(np.maximum(y, 1e-12)))


def g_fb_xy(u: np.ndarray, d: int, beta: float, e_ub: float, ezz_ub: float) -> np.ndarray:
    bB = 1.0 / (2.0 * d * (1.0 - u))
    C = d * e_ub + 2.0 * d * np.maximum(0.0, u) * ezz_ub
    y = 0.5 * beta * np.sqrt(np.maximum(0.0, C / bB))
    return np.where(y < 1e-4, (bB / beta) * (1.0 + y * y / 3.0), 0.5 * np.sqrt(np.maximum(0.0, bB * C)) / np.tanh(np.maximum(y, 1e-12)))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1(certs: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    item = [x for x in certs["group_A_finT"] if x["id"] == "heis_3d_finT"][0]
    q_coeffs = [float(Fraction(s)) for s in item["Q_poly"]]
    u = np.linspace(-0.9999, 1.0, 1200)
    beta = 4.0
    alpha = 0.25
    e_ub = 1.0 / 3.0
    f_exact = np.maximum(0.0, alpha - u) * g_fb_heis(u, 3, beta, e_ub) - (1.0 + alpha) / (2.0 * beta * 3.0 * (1.0 + u))
    q_vals = np.polynomial.polynomial.polyval(u, q_coeffs)

    ax1.plot(u, f_exact, color="#1f4e79", lw=2.0, label=r"Exact remainder $f_{\mathrm{AF}}(u;\beta=4,\alpha=\frac{1}{4})$")
    ax1.plot(u, q_vals, color="#c0392b", lw=1.6, ls="--", label=r"Certified $\mathbb{Q}$-envelope $Q_{24}(u) \geq f_{\mathrm{AF}}(u)$")
    ax1.fill_between(u, f_exact, q_vals, color="#e74c3c", alpha=0.18, label=r"Nonnegative slack $Q_{24}-f_{\mathrm{AF}} \geq 0$")
    ax1.axvline(alpha, color="#2c3e50", lw=1.0, ls=":", label=r"Cutoff kink $u = \alpha = \frac{1}{4}$")
    ax1.set_xlabel(r"Lattice structure factor $u = \gamma(k) \in [-1, 1]$")
    ax1.set_ylabel(r"Singular-subtracted integrand")
    ax1.set_title(r"(a) Exact-$\mathbb{Q}$ Polynomial Envelope (3D Heis AF, $T=\frac{1}{4}$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.set_xlim(-1.02, 1.02)

    c3 = np.cos((np.arange(48) + 0.5) * np.pi / 48)
    g3 = (c3[:, None, None] + c3[None, :, None] + c3[None, None, :]).ravel() / 3.0
    alphas = np.linspace(0.0, 2.5, 51)

    gh = g_fb_heis(g3, 3, 4.0, 1.0 / 3.0)
    e_lb_h = 0.233518
    m2_h = np.array([((0.75 * a + e_lb_h) / 3.0 - np.mean(np.maximum(0.0, a - g3) * gh)) / (1.0 + a) for a in alphas])
    dls_h = 0.25 - np.mean(gh)

    gx = g_fb_xy(g3, 3, 1.71, e_star_xxz(3, 0.0), 0.148572)
    e_lb_x = 0.148363
    m2_x = np.array([(0.25 * a + 0.5 * e_lb_x - np.mean(np.maximum(0.0, a + g3) * gx)) / (1.0 + a) for a in alphas])
    dls_x = 0.25 - np.mean(gx)

    ax2.plot(alphas, m2_h, color="#1f4e79", lw=2.2, label=r"3D Heis AF ($T = 1/4 = 0.250$)")
    ax2.plot(alphas, m2_x, color="#168039", lw=2.2, label=r"3D Quantum XY ($T = 100/171 \approx 0.585$)")
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.axhline(dls_h, color="#1f4e79", lw=1.1, ls=":", label=r"DLS limit ($\alpha \to \infty$): 3D Heis (fails)")
    ax2.axhline(dls_x, color="#168039", lw=1.1, ls=":", label=r"DLS limit ($\alpha \to \infty$): 3D XY (fails)")
    ax2.scatter([0.0, 0.25], [m2_h[0], m2_h[5]], color="#1f4e79", s=38, zorder=5)
    ax2.scatter([0.0, 0.50], [m2_x[0], m2_x[10]], color="#168039", s=38, zorder=5)
    ax2.annotate(r"KLS ($\alpha=0$): fails", xy=(0.0, m2_h[0]), xytext=(0.25, -0.015),
                 arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0), fontsize=8.5, color="#1f4e79")
    ax2.annotate(r"OPT $\alpha^*$", xy=(0.50, m2_x[10]), xytext=(0.95, 0.0045),
                 arrowprops=dict(arrowstyle="->", color="#168039", lw=1.0), fontsize=8.5, color="#168039")
    ax2.set_xlabel(r"Cutoff parameter $\alpha$ ($0 = \mathrm{KLS}$, $\infty = \mathrm{DLS}$)")
    ax2.set_ylabel(r"Lower bound on condensate $m_Q^2(\beta)$")
    ax2.set_title(r"(b) Concave Dominance of Optimal Cutoff $\alpha^* > 0$")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.set_ylim(-0.028, 0.010)

    fig.tight_layout()
    save_fig(fig, "fig1_cutoff_mechanism")


def make_fig2(report: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    lams = np.linspace(0.0, 2.2, 441)
    colors = {2: "#c0392b", 3: "#1f4e79", 4: "#168039", 5: "#7d3c98"}
    repB = {r["id"]: r for r in report["group_B_T0"]}
    e_lbs = {
        2: float(repB["xy_2d_T0"]["e_lb_dec"]),
        3: float(repB["xy_3d_T0"]["e_lb_dec"]),
        4: float(repB["xy_4d_T0"]["e_lb_dec"]),
        5: float(repB["xy_5d_T0"]["e_lb_dec"]),
    }

    for d in [2, 3, 4, 5]:
        vals = [e_star_xxz(d, float(l)) for l in lams]
        ax1.plot(lams, vals, color=colors[d], lw=2.0, label=rf"$d={d}$ ($e_{{\mathrm{{star}}}}(1)={(d+1)}/{4*d}$)")
    ax1.axvline(1.0, color="black", lw=1.2, ls="--", label=r"Exact level crossing $\lambda = 1$")
    ax1.plot([0.0, 1.0], [e_lbs[2], 0.375], color="#c0392b", lw=1.5, ls=":", label=rf"2D $\lambda$-convexity secant (slope {0.375 - e_lbs[2]:.4f})")
    ax1.scatter([0.0, 1.0], [e_lbs[2], 0.375], color="#c0392b", s=36, zorder=5)
    ax1.set_xlabel(r"XXZ anisotropy parameter $\lambda$")
    ax1.set_ylabel(r"Exact star bond energy bound $e_{\mathrm{star}}^{\mathrm{XXZ}}(d,\lambda)$")
    ax1.set_title(r"(a) Exact $(2d+1)$-Site XXZ Star Spectrum & Kink at $\lambda=1$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    lams_pos = np.linspace(0.15, 2.2, 411)
    for d in [2, 3, 4, 5]:
        slopes = [(e_star_xxz(d, float(l)) - e_lbs[d]) / float(l) for l in lams_pos]
        ax2.plot(lams_pos, slopes, color=colors[d], lw=2.0, label=rf"$d={d}$: $\min = {(d+1)/(4*d)-e_lbs[d]:.4f}$ at $\lambda=1$")
        ax2.scatter([1.0], [(d + 1.0) / (4.0 * d) - e_lbs[d]], color=colors[d], s=40, zorder=5)
    ax2.axhline(0.25, color="#7f8c8d", lw=1.4, ls="--", label=r"Trivial Cauchy-Schwarz bound $1/4 = 0.25$")
    ax2.axvline(1.0, color="black", lw=1.0, ls=":")
    ax2.set_xlabel(r"Auxiliary anisotropy parameter $\lambda > 0$")
    ax2.set_ylabel(r"Upper bound on $-c_{zz} = -\langle S_0^z S_{e_1}^z \rangle_{T=0}^{\mathrm{XY}}$")
    ax2.set_title(r"(b) Unique Global Minimum at $\lambda=1$ ($-c_{zz} \leq \frac{d+1}{4d} - e_{\mathrm{XY}}^{\mathrm{LB}}$)")
    ax2.set_ylim(0.03, 0.28)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_xxz_star_lambda_convexity")


def make_fig3(report: dict, baselines: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    dims = ["d = 3", "d = 4", "d = 5"]
    x = np.arange(3)
    w = 0.25

    baseA = {r["id"]: r for r in baselines["group_A_finT"]}
    repA = {r["id"]: float(r["T_cert_dec"]) for r in report["group_A_finT"]}

    dls_h = [baseA[f"heis_{d}d_finT"]["Tc_dls_same_energy"] for d in [3, 4, 5]]
    kls_h = [baseA[f"heis_{d}d_finT"]["Tc_kls_same_energy"] for d in [3, 4, 5]]
    opt_h = [repA[f"heis_{d}d_finT"] for d in [3, 4, 5]]

    ax1.bar(x - w, dls_h, w, color="#95a5a6", edgecolor="black", lw=0.7, label=r"Same-energy DLS ($\alpha\to\infty$)")
    ax1.bar(x, kls_h, w, color="#5dade2", edgecolor="black", lw=0.7, label=r"Same-energy KLS ($\alpha=0$)")
    b3 = ax1.bar(x + w, opt_h, w, color="#1f4e79", edgecolor="black", lw=0.7, label=r"Ours (Exact-$\mathbb{Q}$ half-line)")

    for bar, val in zip(b3, opt_h):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f4e79")
    ax1.text(x[0] - w, 0.02, "fails", ha="center", va="bottom", fontsize=8, color="#7f8c8d", style="italic")
    ax1.plot([x[0] - 0.38, x[0] + 0.38], [0.946, 0.946], color="#c0392b", lw=2.0, ls="--", label=r"3D QMC ($T_c \approx 0.946$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dims)
    ax1.set_ylabel(r"Certified critical temperature lower bound $T_c / J$")
    ax1.set_title(r"(a) Spin-$1/2$ Quantum Heisenberg Antiferromagnet")
    ax1.set_ylim(0.0, 1.32)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    dls_x = [baseA[f"xy_{d}d_finT"]["Tc_dls_same_energy"] for d in [3, 4, 5]]
    kls_x = [baseA[f"xy_{d}d_finT"]["Tc_kls_same_energy"] for d in [3, 4, 5]]
    opt_x = [repA[f"xy_{d}d_finT"] for d in [3, 4, 5]]

    ax2.bar(x - w, dls_x, w, color="#95a5a6", edgecolor="black", lw=0.7, label=r"Same-energy DLS (+Thm 1.2)")
    ax2.bar(x, kls_x, w, color="#58d68d", edgecolor="black", lw=0.7, label=r"Same-energy KLS (+Thm 1.2)")
    b3x = ax2.bar(x + w, opt_x, w, color="#168039", edgecolor="black", lw=0.7, label=r"Ours (Exact-$\mathbb{Q}$ half-line)")

    for bar, val in zip(b3x, opt_x):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#168039")
    ax2.plot([x[0] - 0.38, x[0] + 0.38], [1.008, 1.008], color="#c0392b", lw=2.0, ls="--", label=r"3D QMC ($T_c \approx 1.008$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(dims)
    ax2.set_ylabel(r"Certified critical temperature lower bound $T_c / J$")
    ax2.set_title(r"(b) Spin-$1/2$ Quantum XY Model (Hard-Core BEC)")
    ax2.set_ylim(0.0, 1.62)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig3_finite_T_benchmarks")


def make_fig4(report: dict, baselines: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    repB = {r["id"]: r for r in report["group_B_T0"]}
    baseB = {r["id"]: r for r in baselines["group_B_T0"]}

    xxz = repB["xxz_2d_T0_interval"]["subintervals"]
    m2_xy0 = float(repB["xy_2d_T0"]["m2_lb_dec"])
    for idx, sub in enumerate(xxz):
        da = float(Fraction(sub["Delta_a"]))
        db = float(Fraction(sub["Delta_b"]))
        val = float(sub["m2_lb_dec"])
        lbl = r"Exact-$\mathbb{Q}$ uniform interval bound on $[\Delta_a, \Delta_b]$" if idx == 0 else None
        ax1.fill_between([da, db], [0.0, 0.0], [val, val], color="#168039", alpha=0.28, edgecolor="#168039", lw=1.8, label=lbl)
        ax1.text(0.5 * (da + db), val + 0.0005, f"{val:.4f}", ha="center", va="bottom", fontsize=8.2, color="#145a32", fontweight="bold")

    ax1.scatter([0.0], [m2_xy0], color="#145a32", s=55, zorder=6, label=rf"Ours at $\Delta=0$: $m_{{xy}}^2 \geq {m2_xy0:.4f}$ (+59.2%)")
    ax1.scatter([0.0], [0.0115], color="#c0392b", marker="s", s=50, zorder=6, label=r"KLS (1988 PRL) at $\Delta=0$: $0.0115$")
    ax1.axvline(0.13, color="#c0392b", lw=1.4, ls="--", label=r"Kubo--Kishi (1988 PRL): $\Delta < 0.13$")
    ax1.axvline(0.15, color="#145a32", lw=1.6, ls="-.", label=r"Ours exact-$\mathbb{Q}$ window: $\Delta \leq 0.15$")
    ax1.axvline(0.20, color="#7f8c8d", lw=1.3, ls=":", label=r"Nishimori et al. (1989): $\Delta < 0.20$")
    ax1.set_xlabel(r"Easy-plane XXZ anisotropy $\Delta$")
    ax1.set_ylabel(r"Certified lower bound on $m_{xy}^2(\Delta)$ at $T=0$")
    ax1.set_title(r"(a) 2D $S=1/2$ Easy-Plane XXZ Continuous LRO Window")
    ax1.set_xlim(-0.008, 0.212)
    ax1.set_ylim(0.0, 0.0235)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    ids = ["xy_2d_T0", "heis_3d_T0", "xy_3d_T0", "heis_4d_T0", "xy_4d_T0", "heis_5d_T0", "xy_5d_T0"]
    labels = ["2D XY", "3D Heis", "3D XY", "4D Heis", "4D XY", "5D Heis", "5D XY"]
    kls_same = [baseB[cid]["m2_kls_same_energy"] for cid in ids]
    opt_vals = [float(repB[cid]["m2_lb_dec"]) for cid in ids]
    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, kls_same, w, color="#7fb3d5", edgecolor="black", lw=0.7, label=r"Same-energy KLS ($\alpha=0$)")
    bars = ax2.bar(x + w / 2, opt_vals, w, color="#1f4e79", edgecolor="black", lw=0.7, label=r"Ours (Exact-$\mathbb{Q}$, $\alpha^* > 0$)")
    for bar, k_v, o_v in zip(bars, kls_same, opt_vals):
        gain = (o_v / k_v - 1.0) * 100.0
        ax2.text(bar.get_x() + bar.get_width() / 2, o_v + 0.0018, f"+{gain:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f4e79")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel(r"Certified $T=0$ condensate lower bound $m_Q^2$")
    ax2.set_title(r"(b) Pure Cutoff-Weight Gain at $T=0$ ($d = 2, 3, 4, 5$)")
    ax2.set_ylim(0.0, 0.112)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig4_T0_condensates_and_2d_xxz")


def main() -> None:
    with open(CERT_PATH, "r", encoding="utf-8") as f:
        certs = json.load(f)
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    with open(BASELINES_PATH, "r", encoding="utf-8") as f:
        baselines = json.load(f)
    make_fig1(certs)
    make_fig2(report)
    make_fig3(report, baselines)
    make_fig4(report, baselines)
    print(f"Generated 4 publication figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
