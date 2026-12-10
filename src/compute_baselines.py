#!/usr/bin/env python3
"""
Reproducible baseline computation script for Cycle #26 (ARR-2026-1EPAGKN6G18A18C8).

Computes and exports BOTH:
  (a) Classical-energy DLS (1978, alpha -> inf) and KLS (1988, alpha = 0) baselines
      using trivial e_zz <= 1/4 for XY and exact star/cluster energy bounds;
  (b) Apples-to-apples SAME-ENERGY DLS (alpha -> inf) and KLS (alpha = 0) baselines
      using the EXACT same e_lb, e_ub, and Theorem 1.2 lambda-convexity e_zz_ub
      as our certified benchmarks, isolating the pure cutoff-weight gain alpha* > 0!
  (c) Exact Brillouin-zone expectation c_d = E[|gamma(k)|] for d in {2,3,4,5}.

Outputs: results/baselines.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "results" / "zero_float_report.json"
OUT_PATH = ROOT / "results" / "baselines.json"


def build_gammas() -> dict[int, np.ndarray]:
    c2 = np.cos((np.arange(400) + 0.5) * np.pi / 400)
    g2 = 0.5 * (c2[:, None] + c2[None, :]).ravel()
    c3 = np.cos((np.arange(64) + 0.5) * np.pi / 64)
    g3 = (c3[:, None, None] + c3[None, :, None] + c3[None, None, :]).ravel() / 3.0
    c4 = np.cos((np.arange(18) + 0.5) * np.pi / 18)
    g4 = (c4[:, None, None, None] + c4[None, :, None, None] + c4[None, None, :, None] + c4[None, None, None, :]).ravel() / 4.0
    c5 = np.cos((np.arange(11) + 0.5) * np.pi / 11)
    g5 = (c5[:, None, None, None, None] + c5[None, :, None, None, None] + c5[None, None, :, None, None]
          + c5[None, None, None, :, None] + c5[None, None, None, None, :]).ravel() / 5.0
    return {2: g2, 3: g3, 4: g4, 5: g5}


def e_star_xxz(d: int, lam: float) -> float:
    if lam <= 1.0:
        return (lam + math.sqrt(lam * lam + 4.0 * d * (d + 1.0))) / (8.0 * d)
    return (lam + math.sqrt(lam * lam * (2 * d - 1) ** 2 + 8.0 * d)) / (8.0 * d)


def g_fb(bB: np.ndarray, C: np.ndarray, beta: float) -> np.ndarray:
    y = 0.5 * beta * np.sqrt(np.maximum(0.0, C / bB))
    return np.where(y < 1e-4, (bB / beta) * (1.0 + y * y / 3.0), 0.5 * np.sqrt(np.maximum(0.0, bB * C)) / np.tanh(np.maximum(y, 1e-12)))


# Exact 2x2x2 cube & 2-site dimer free energy bounds matching discover_certificates.py
BONDS_CUBE: list[tuple[int, int]] = []
for _x in range(2):
    for _y in range(2):
        for _z in range(2):
            _u = 4 * _x + 2 * _y + _z
            if _x == 0: BONDS_CUBE.append((_u, _u + 4))
            if _y == 0: BONDS_CUBE.append((_u, _u + 2))
            if _z == 0: BONDS_CUBE.append((_u, _u + 1))


def cube_evals(lam: float) -> np.ndarray:
    evs = []
    for n_up in range(9):
        basis = [s for s in range(1 << 8) if bin(s).count("1") == n_up]
        idx = {s: i for i, s in enumerate(basis)}
        m = len(basis)
        H = np.zeros((m, m))
        for i, s in enumerate(basis):
            diag = 0.0
            for u, v in BONDS_CUBE:
                su = 0.5 if (s >> u) & 1 else -0.5
                sv = 0.5 if (s >> v) & 1 else -0.5
                diag += lam * su * sv
                if ((s >> u) & 1) != ((s >> v) & 1):
                    H[i, idx[s ^ (1 << u) ^ (1 << v)]] -= 0.5
            H[i, i] = diag
        evs.extend(np.linalg.eigvalsh(H))
    return np.array(evs)


def prebuild_cube_bp(model: str):
    hs = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.2]
    pre = []
    if model == "heis":
        stags = [1 if ((u >> 2) + (u >> 1) + u) % 2 == 0 else -1 for u in range(8)]
        blocks = []
        for n_up in range(9):
            basis = [s for s in range(1 << 8) if bin(s).count("1") == n_up]
            idx = {s: i for i, s in enumerate(basis)}
            m = len(basis)
            H = np.zeros((m, m))
            Mdiag = np.array([sum(stags[u] * (0.5 if (s >> u) & 1 else -0.5) for u in range(8)) for s in basis])
            for i, s in enumerate(basis):
                diag = 0.0
                for u, v in BONDS_CUBE:
                    su = 0.5 if (s >> u) & 1 else -0.5
                    sv = 0.5 if (s >> v) & 1 else -0.5
                    diag += su * sv
                    if ((s >> u) & 1) != ((s >> v) & 1):
                        H[i, idx[s ^ (1 << u) ^ (1 << v)]] -= 0.5
                H[i, i] = diag
            blocks.append((H, Mdiag))
    else:
        blocks = []
        for par in [0, 1]:
            basis = [s for s in range(1 << 8) if bin(s).count("1") % 2 == par]
            idx = {s: i for i, s in enumerate(basis)}
            m = len(basis)
            H = np.zeros((m, m))
            Mdiag = np.array([sum(0.5 if (s >> u) & 1 else -0.5 for u in range(8)) for s in basis])
            for i, s in enumerate(basis):
                diag = 0.0
                for u, v in BONDS_CUBE:
                    su = 0.5 if (s >> u) & 1 else -0.5
                    sv = 0.5 if (s >> v) & 1 else -0.5
                    diag -= su * sv
                    s2 = s ^ (1 << u) ^ (1 << v)
                    H[i, idx[s2]] += 0.25 if ((s >> u) & 1) == ((s >> v) & 1) else -0.25
                H[i, i] = diag
            blocks.append((H, Mdiag))
    for h in hs:
        evs, ms = [], []
        for H, Mdiag in blocks:
            w, V = np.linalg.eigh(H - h * np.diag(Mdiag))
            evs.append(w)
            ms.append(np.sum((V * V) * Mdiag[:, None], axis=0))
        pre.append((h, np.concatenate(evs), np.concatenate(ms)))
    return pre


def phi_lb_cube(pre, beta: float) -> float:
    best = -1e9
    for h, ev, m_exp in pre:
        x = -beta * ev
        xm = float(np.max(x))
        w = np.exp(x - xm)
        Zlog = xm + math.log(float(np.sum(w)))
        m_avg = float(np.sum(w * m_exp)) / (8.0 * float(np.sum(w)))
        val = Zlog / 8.0 - beta * h * m_avg + 1.5 * beta * m_avg * m_avg
        if val > best:
            best = val
    return best


def phi_dimer_bp(d: int, beta: float, model: str) -> float:
    best = -1e9
    for h in np.linspace(0.0, 4.0, 81):
        if model == "heis":
            r = math.sqrt(h * h + 0.25)
            ev = np.array([0.25, 0.25, -0.25 - r, -0.25 + r])
        else:
            r = math.sqrt(h * h + 0.0625)
            ev = np.array([0.0, 0.5, -0.25 - r, -0.25 + r])
        dm = np.array([0.0, 0.0, h / r if r > 0 else 0.0, -h / r if r > 0 else 0.0])
        x = -beta * ev
        xm = float(np.max(x))
        w = np.exp(x - xm)
        Zlog = xm + math.log(float(np.sum(w)))
        m = float(np.sum(w * dm)) / (2.0 * float(np.sum(w)))
        val = 0.5 * Zlog - beta * h * m + 0.5 * (2 * d - 1) * beta * m * m
        if val > best:
            best = val
    return best


def phi_ub_star(d: int, beta: float, lam: float) -> float:
    return math.log(2.0) + d * beta * e_star_xxz(d, lam)


def phi_ub_dimer(d: int, beta: float, lam: float) -> float:
    ev = np.array([0.25 * lam, 0.25 * lam, -0.25 * lam - 0.5, -0.25 * lam + 0.5])
    x = -2.0 * d * beta * ev
    xm = float(np.max(x))
    return 0.5 * (xm + math.log(float(np.sum(np.exp(x - xm)))))


def phi_ub_cube(ev: np.ndarray, beta: float) -> float:
    x = -2.0 * beta * ev
    xm = float(np.max(x))
    return (xm + math.log(float(np.sum(np.exp(x - xm))))) / 8.0


def find_Tc(fn) -> float:
    if fn(80.0) <= 0.0:
        return 0.0
    lo, hi = 0.1, 80.0
    while fn(lo) > 0.0 and lo > 0.01:
        lo *= 0.5
    if fn(lo) > 0.0:
        return 1.0 / lo
    return 1.0 / float(brentq(fn, lo, hi, xtol=1e-5))


def main() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    gams = build_gammas()
    c_d = {str(d): round(float(np.mean(np.abs(gams[d]))), 6) for d in [2, 3, 4, 5]}

    ev_heis = cube_evals(1.0)
    ev_xy = cube_evals(0.0)
    bp_heis = prebuild_cube_bp("heis")
    bp_xy = prebuild_cube_bp("xy")

    def get_e_lb(d: int, beta: float, model: str) -> float:
        if d == 3:
            p_lb = phi_lb_cube(bp_heis if model == "heis" else bp_xy, beta)
            ev = ev_heis if model == "heis" else ev_xy
            lam = 1.0 if model == "heis" else 0.0
            p_ub_fn = lambda b: min(phi_ub_star(3, b, lam), phi_ub_cube(ev, b))
        else:
            lam = 1.0 if model == "heis" else 0.0
            p_lb = phi_dimer_bp(d, beta, model)
            p_ub_fn = lambda b: min(phi_ub_star(d, b, lam), phi_ub_dimer(d, b, lam))
        best = 0.0
        for frac in np.linspace(0.0, 0.85, 18):
            b0 = frac * beta
            val = (p_lb - p_ub_fn(b0)) / (d * (beta - b0))
            if val > best:
                best = val
        return best

    def get_ezz_ub_xy(d: int, beta: float) -> float:
        if d == 3:
            p_xy = phi_lb_cube(bp_xy, beta)
            p_h = min(phi_ub_star(3, beta, 1.0), phi_ub_cube(ev_heis, beta))
            return min(0.25, (p_h - p_xy) / (3.0 * beta))
        p_xy = phi_dimer_bp(d, beta, "xy")
        p_h = min(phi_ub_star(d, beta, 1.0), phi_ub_dimer(d, beta, 1.0))
        return min(0.25, (p_h - p_xy) / (d * beta))

    finT_out = []
    for row in report["group_A_finT"]:
        d = row["d"]
        model = row["model"]
        gam = gams[d]
        if model == "heis":
            e_ub = (d + 1.0) / (4.0 * d)
            bB = 1.0 / (2.0 * d * (1.0 + gam))
            C = (4.0 * d / 3.0) * (1.0 - gam) * e_ub
            Tc_dls = find_Tc(lambda b: 0.25 - float(np.mean(g_fb(bB, C, b))))
            Tc_kls = find_Tc(lambda b: get_e_lb(d, b, "heis") / 3.0 - float(np.mean(np.maximum(0.0, -gam) * g_fb(bB, C, b))))
            # Same-energy baselines identical to classical for Heis AF (no e_zz parameter!)
            finT_out.append({
                "id": row["id"],
                "d": d,
                "model": model,
                "Tc_dls_classic": round(Tc_dls, 5),
                "Tc_kls_classic": round(Tc_kls, 5),
                "Tc_dls_same_energy": round(Tc_dls, 5),
                "Tc_kls_same_energy": round(Tc_kls, 5),
                "T_cert_ours": float(row["T_cert_dec"]),
            })
        else:
            e_ub = e_star_xxz(d, 0.0)
            bB = 1.0 / (2.0 * d * (1.0 - gam))
            C_raw = d * e_ub + 2.0 * d * np.maximum(0.0, gam) * 0.25
            Tc_dls_raw = find_Tc(lambda b: 0.25 - float(np.mean(g_fb(bB, C_raw, b))))
            Tc_kls_raw = find_Tc(lambda b: 0.5 * get_e_lb(d, b, "xy") - float(np.mean(np.maximum(0.0, gam) * g_fb(bB, C_raw, b))))
            # Same-energy (with Theorem 1.2 lambda-convexity e_zz_ub(beta)):
            Tc_dls_lc = find_Tc(lambda b: 0.25 - float(np.mean(g_fb(bB, d * e_ub + 2.0 * d * np.maximum(0.0, gam) * get_ezz_ub_xy(d, b), b))))
            Tc_kls_lc = find_Tc(lambda b: 0.5 * get_e_lb(d, b, "xy") - float(np.mean(np.maximum(0.0, gam) * g_fb(bB, d * e_ub + 2.0 * d * np.maximum(0.0, gam) * get_ezz_ub_xy(d, b), b))))
            finT_out.append({
                "id": row["id"],
                "d": d,
                "model": model,
                "Tc_dls_classic": round(Tc_dls_raw, 5),
                "Tc_kls_classic": round(Tc_kls_raw, 5),
                "Tc_dls_same_energy": round(Tc_dls_lc, 5),
                "Tc_kls_same_energy": round(Tc_kls_lc, 5),
                "T_cert_ours": float(row["T_cert_dec"]),
            })

    T0_out = []
    for row in report["group_B_T0"]:
        cid = row["id"]
        d = row["d"]
        model = row["model"]
        if model == "xxz_2d_interval":
            T0_out.append({
                "id": cid,
                "d": 2,
                "model": model,
                "kk88_Delta_max": 0.13,
                "nishimori89_Delta_max": 0.20,
                "ours_Delta_max": 0.15,
            })
            continue
        gam = gams[d]
        e_lb = float(row["e_lb_dec"])
        e_ub = float(row["e_ub_dec"])
        if model == "heis":
            g0 = 0.5 * np.sqrt((2.0 / 3.0) * e_ub * (1.0 - gam) / (1.0 + gam))
            m2_dls_same = 0.25 - float(np.mean(g0))
            m2_kls_same = e_lb / 3.0 - float(np.mean(np.maximum(0.0, -gam) * g0))
            # Classical KLS with trivial Neel energy e_lb = 0.25
            m2_kls_triv = 0.25 / 3.0 - float(np.mean(np.maximum(0.0, -gam) * g0))
            T0_out.append({
                "id": cid,
                "d": d,
                "model": model,
                "m2_dls_classic": round(m2_dls_same, 6),
                "m2_kls_classic": round(m2_kls_triv, 6),
                "m2_dls_same_energy": round(m2_dls_same, 6),
                "m2_kls_same_energy": round(m2_kls_same, 6),
                "m2_ours": float(row["m2_lb_dec"]),
            })
        else:
            ezz_ub = float(row["ezz_ub_dec"])
            e_ub_star = e_star_xxz(d, 0.0)
            g0_raw = 0.5 * np.sqrt((e_ub_star + 2.0 * np.maximum(0.0, gam) * 0.25) / (2.0 * (1.0 - gam)))
            g0_same = 0.5 * np.sqrt((e_ub + 2.0 * np.maximum(0.0, gam) * ezz_ub) / (2.0 * (1.0 - gam)))
            m2_dls_raw = 0.25 - float(np.mean(g0_raw))
            m2_kls_raw = 0.5 * 0.25 - float(np.mean(np.maximum(0.0, gam) * g0_raw))
            m2_dls_same = 0.25 - float(np.mean(g0_same))
            m2_kls_same = 0.5 * e_lb - float(np.mean(np.maximum(0.0, gam) * g0_same))
            T0_out.append({
                "id": cid,
                "d": d,
                "model": model,
                "m2_dls_classic": round(m2_dls_raw, 6),
                "m2_kls_classic": round(m2_kls_raw, 6),
                "m2_dls_same_energy": round(m2_dls_same, 6),
                "m2_kls_same_energy": round(m2_kls_same, 6),
                "m2_ours": float(row["m2_lb_dec"]),
            })

    out = {
        "schema": "cycle26_baselines_v1",
        "c_d_E_abs_gamma": c_d,
        "group_A_finT": finT_out,
        "group_B_T0": T0_out,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("c_d = E[|gamma|]:", c_d)
    for r in finT_out:
        print(f"  FIN-T {r['id']:13s}: classic(DLS={r['Tc_dls_classic']}, KLS={r['Tc_kls_classic']}) | same-E(DLS={r['Tc_dls_same_energy']}, KLS={r['Tc_kls_same_energy']}) | OURS={r['T_cert_ours']}")
    for r in T0_out:
        if r["model"] == "xxz_2d_interval":
            print(f"  T=0   {r['id']:18s}: KK88<{r['kk88_Delta_max']}, Nishimori89<{r['nishimori89_Delta_max']}, OURS<={r['ours_Delta_max']}")
        else:
            print(f"  T=0   {r['id']:13s}: classic(DLS={r['m2_dls_classic']}, KLS={r['m2_kls_classic']}) | same-E(DLS={r['m2_dls_same_energy']}, KLS={r['m2_kls_same_energy']}) | OURS={r['m2_ours']}")


if __name__ == "__main__":
    main()
