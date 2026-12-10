#!/usr/bin/env python3
"""
Cycle #26 Certificate-First Discovery & Export Script.

Discovers optimal cutoff-weight quantum infrared sum rule certificates across
14 spin-1/2 benchmarks on Z^d (d in {2, 3, 4, 5}):
  - Group A (6 finite-T benchmarks, full infinite half-line [beta_cert, inf)):
      3D, 4D, 5D S=1/2 Heisenberg AF  (T_c lower bounds)
      3D, 4D, 5D S=1/2 Quantum XY     (T_c lower bounds)
  - Group B (8 zero-temperature T=0 benchmarks):
      2D S=1/2 Quantum XY (Delta = 0)             (m_xy^2 lower bound)
      2D S=1/2 Easy-Plane XXZ (0 <= Delta <= Dmax)(continuous interval LRO)
      3D, 4D, 5D S=1/2 Heisenberg AF (T = 0)      (m_N^2 lower bounds)
      3D, 4D, 5D S=1/2 Quantum XY (T = 0)         (m_xy^2 lower bounds)

Outputs:
  certificates/quantum_cutoff_certs.json  (all exact-Q certificates)
"""

from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, linprog
from scipy.special import ive

ROOT = Path(__file__).resolve().parent.parent
CERT_PATH = ROOT / "certificates" / "quantum_cutoff_certs.json"
SUMMARY_PATH = ROOT / "results" / "discovery_summary.json"


# =============================================================================
# 1. Exact Random-Walk Moments, Watson I_d, Half-Watson J_d, and Star Spectrum
# =============================================================================

def exact_moments_frac(d: int, max_n: int) -> list[Fraction]:
    """Exact rational moments mu_{d, n} = int_{[-pi,pi]^d} gamma(k)^n dk/(2pi)^d."""
    c1 = [
        Fraction(math.comb(n, n // 2), (4 ** (n // 2)) * math.factorial(n))
        if n % 2 == 0
        else Fraction(0)
        for n in range(max_n + 1)
    ]
    poly = [Fraction(1)] + [Fraction(0)] * max_n
    for _ in range(d):
        nxt = [Fraction(0)] * (max_n + 1)
        for i in range(max_n + 1):
            if poly[i] == 0:
                continue
            for j in range(max_n + 1 - i):
                if c1[j] != 0:
                    nxt[i + j] += poly[i] * c1[j]
        poly = nxt
    return [poly[n] * math.factorial(n) / (d ** n) for n in range(max_n + 1)]


def watson_Id(d: int) -> float:
    return float(quad(lambda t: d * (ive(0, t) ** d), 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)[0])


def half_watson_Jd(d: int) -> float:
    return float(
        quad(
            lambda s: (2.0 / math.sqrt(math.pi)) * (ive(0, s * s / d) ** d),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]
    )


def e_star_xxz(d: int, lam: float) -> float:
    """Exact (2d+1)-site spin-1/2 XXZ star bond energy -E_0/(2d) for all d>=1, lam>=0."""
    if lam <= 1.0:
        return (lam + math.sqrt(lam * lam + 4.0 * d * (d + 1.0))) / (8.0 * d)
    return (lam + math.sqrt(lam * lam * (2 * d - 1) ** 2 + 8.0 * d)) / (8.0 * d)


def frac_str(x: float, max_den: int = 10**7) -> str:
    f = Fraction(x).limit_denominator(max_den)
    return f"{f.numerator}/{f.denominator}"


def frac_up_str(x: float, den: int = 10**7) -> str:
    n = math.ceil(x * den)
    f = Fraction(n, den)
    return f"{f.numerator}/{f.denominator}"


def frac_dn_str(x: float, den: int = 10**7) -> str:
    n = math.floor(x * den)
    f = Fraction(n, den)
    return f"{f.numerator}/{f.denominator}"


# =============================================================================
# 2. Cluster Hamiltonians & Exact-Q Spectral/Variational Certificate Builders
# =============================================================================

BONDS_CUBE: list[tuple[int, int]] = []
for _x in range(2):
    for _y in range(2):
        for _z in range(2):
            _u = 4 * _x + 2 * _y + _z
            if _x == 0:
                BONDS_CUBE.append((_u, _u + 4))
            if _y == 0:
                BONDS_CUBE.append((_u, _u + 2))
            if _z == 0:
                BONDS_CUBE.append((_u, _u + 1))

BONDS_3X3: list[tuple[int, int]] = []
for _r in range(3):
    for _c in range(3):
        _u = 3 * _r + _c
        if _c + 1 < 3:
            BONDS_3X3.append((_u, _u + 1))
        if _r + 1 < 3:
            BONDS_3X3.append((_u, _u + 3))

EXT_PAIRS_3X3 = [(2, 0), (5, 3), (8, 6), (6, 0), (7, 1), (8, 2)]


def build_cube_sz_block(n_up: int, lam: float) -> tuple[list[int], np.ndarray]:
    """Build exact 2x2x2 cube Hamiltonian block for fixed n_up (lam=1 Heis, lam=0 XY)."""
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
    return basis, H


def export_cube_ub_cert(lam: float, scale: int = 100000) -> dict[str, Any]:
    """
    Export integer-scaled approximate orthogonal eigenbases Q_b and approximate
    eigenvalues d_b for the 5 unique S_z blocks (n_up = 0..4, weights 2,2,2,2,1).
    Verified in verify_zero_float.py via Ostrowski-Weyl-Gershgorin congruence!
    """
    blocks_out = []
    all_ev_lb = []
    for n_up in range(5):
        weight = 2 if n_up < 4 else 1
        _, H = build_cube_sz_block(n_up, lam)
        w, V = np.linalg.eigh(H)
        Q_int = np.rint(V * scale).astype(int)
        # Recompute diagonal of Q^T H Q / scale^2 for tightest d_i
        Qf = Q_int.astype(float) / scale
        E_orth = Qf.T @ Qf - np.eye(len(w))
        eta = float(np.max(np.sum(np.abs(E_orth), axis=0)))
        M_H = Qf.T @ H @ Qf
        d_approx = np.diag(M_H)
        d_int = np.rint(d_approx * scale).astype(int)
        E_H = M_H - np.diag(d_int.astype(float) / scale)
        tau = float(np.max(np.sum(np.abs(E_H), axis=0)))
        c_shift = 6.0  # Gershgorin bound: ||H_cube||_1 <= 12*(0.25*|lam| + 0.5) <= 9, exact check <= 6 for lam<=1
        # Check exact Gershgorin lower bound of H
        g_lb = float(np.min(np.diag(H) - (np.sum(np.abs(H), axis=1) - np.abs(np.diag(H)))))
        c_shift = max(6.0, math.ceil(-g_lb))
        ev_lb = [(float(di) / scale - tau - 2.0 * c_shift * eta) / (1.0 + eta) for di in d_int]
        for _ in range(weight):
            all_ev_lb.extend(ev_lb)
        blocks_out.append({
            "n_up": n_up,
            "weight": weight,
            "dim": len(w),
            "scale": scale,
            "c_shift": int(c_shift),
            "d_int": d_int.tolist(),
            "Q_int": Q_int.tolist(),
            "eta_float": eta,
            "tau_float": tau,
        })
    return {"lam": frac_str(lam), "blocks": blocks_out, "ev_lb_preview": all_ev_lb}


def export_cube_bp_state_heis(beta: float, h: float, rank: int = 24, vec_scale: int = 100000) -> dict[str, Any]:
    """
    Build a compact exact-Q variational density matrix on the 2x2x2 cube for Heisenberg AF
    at (beta, h): top `rank` Boltzmann-weighted eigenstates across S_z blocks (all 9 blocks).
    Stored as integer vectors inside their S_z blocks (exact orthogonalization done per block
    in exact-Q by verify_zero_float.py!).
    """
    stags = [1 if ((u >> 2) + (u >> 1) + u) % 2 == 0 else -1 for u in range(8)]
    candidates = []
    for n_up in range(9):
        basis, H = build_cube_sz_block(n_up, 1.0)
        Mdiag = np.array([
            sum(stags[u] * (0.5 if (s >> u) & 1 else -0.5) for u in range(8))
            for s in basis
        ])
        w, V = np.linalg.eigh(H - h * np.diag(Mdiag))
        for j in range(len(w)):
            candidates.append((w[j], n_up, V[:, j]))
    candidates.sort(key=lambda t: t[0])
    top = candidates[:rank]
    e_min = top[0][0]
    raw_weights = np.array([math.exp(-beta * (t[0] - e_min)) for t in top])
    probs = raw_weights / np.sum(raw_weights)
    # Quantize probabilities to positive rationals summing to 1
    p_den = 10**6
    p_ints = [max(1, int(round(p * p_den))) for p in probs]
    p_ints[0] += p_den - sum(p_ints)
    # Group integer vectors by n_up block
    by_block: dict[int, list[dict[str, Any]]] = {}
    for (_, n_up, v), p_num in zip(top, p_ints):
        v_int = np.rint(v * vec_scale).astype(int).tolist()
        if all(x == 0 for x in v_int):
            v_int[int(np.argmax(np.abs(v)))] = vec_scale
        by_block.setdefault(n_up, []).append({"p_num": int(p_num), "v_int": v_int})
    return {
        "model": "heis",
        "beta": frac_str(beta),
        "h": frac_str(h),
        "p_den": p_den,
        "vec_scale": vec_scale,
        "blocks": [{"n_up": k, "states": by_block[k]} for k in sorted(by_block)],
    }


def build_cube_xy_parity_blocks() -> list[tuple[list[int], np.ndarray, np.ndarray]]:
    """Build two 128x128 parity blocks of rotated XY cube H = -sum(SzSz + SySy), M = sum Sz."""
    blocks = []
    for par in [0, 1]:
        basis = [s for s in range(1 << 8) if bin(s).count("1") % 2 == par]
        idx = {s: i for i, s in enumerate(basis)}
        m = len(basis)
        H = np.zeros((m, m))
        Mdiag = np.zeros(m)
        for i, s in enumerate(basis):
            Mdiag[i] = sum(0.5 if (s >> u) & 1 else -0.5 for u in range(8))
            diag = 0.0
            for u, v in BONDS_CUBE:
                su = 0.5 if (s >> u) & 1 else -0.5
                sv = 0.5 if (s >> v) & 1 else -0.5
                diag -= su * sv
                s2 = s ^ (1 << u) ^ (1 << v)
                H[i, idx[s2]] += 0.25 if ((s >> u) & 1) == ((s >> v) & 1) else -0.25
            H[i, i] = diag
        blocks.append((basis, H, Mdiag))
    return blocks


CUBE_XY_PAR = build_cube_xy_parity_blocks()


def export_cube_bp_state_xy(beta: float, h: float, rank: int = 24, vec_scale: int = 100000) -> dict[str, Any]:
    """Export compact exact-Q variational density matrix for 3D XY cube in parity blocks."""
    candidates = []
    for par, (_, H, Mdiag) in enumerate(CUBE_XY_PAR):
        w, V = np.linalg.eigh(H - h * np.diag(Mdiag))
        for j in range(len(w)):
            candidates.append((w[j], par, V[:, j]))
    candidates.sort(key=lambda t: t[0])
    top = candidates[:rank]
    e_min = top[0][0]
    raw_weights = np.array([math.exp(-beta * (t[0] - e_min)) for t in top])
    probs = raw_weights / np.sum(raw_weights)
    p_den = 10**6
    p_ints = [max(1, int(round(p * p_den))) for p in probs]
    p_ints[0] += p_den - sum(p_ints)
    by_par: dict[int, list[dict[str, Any]]] = {}
    for (_, par, v), p_num in zip(top, p_ints):
        v_int = np.rint(v * vec_scale).astype(int).tolist()
        if all(x == 0 for x in v_int):
            v_int[int(np.argmax(np.abs(v)))] = vec_scale
        by_par.setdefault(par, []).append({"p_num": int(p_num), "v_int": v_int})
    return {
        "model": "xy",
        "beta": frac_str(beta),
        "h": frac_str(h),
        "p_den": p_den,
        "vec_scale": vec_scale,
        "blocks": [{"par": k, "states": by_par[k]} for k in sorted(by_par)],
    }


def eval_cube_bp_phi(cert: dict[str, Any], beta: float) -> float:
    """Fast float preview of exact-Q cube BP lower bound from exported certificate."""
    p_den = cert["p_den"]
    model = cert["model"]
    ent = 0.0
    e_exp = 0.0
    m_exp = 0.0
    stags = [1 if ((u >> 2) + (u >> 1) + u) % 2 == 0 else -1 for u in range(8)]
    for blk in cert["blocks"]:
        if model == "heis":
            basis, H = build_cube_sz_block(blk["n_up"], 1.0)
            Mdiag = np.array([sum(stags[u] * (0.5 if (s >> u) & 1 else -0.5) for u in range(8)) for s in basis])
        else:
            _, H, Mdiag = CUBE_XY_PAR[blk["par"]]
        # Gram-Schmidt orthogonalize integer vectors
        orth_vecs = []
        for st in blk["states"]:
            v = np.array(st["v_int"], dtype=float)
            for u in orth_vecs:
                v = v - (np.dot(v, u) / np.dot(u, u)) * u
            orth_vecs.append(v)
            nrm2 = np.dot(v, v)
            p = st["p_num"] / p_den
            ent -= p * math.log(p)
            e_exp += p * float(v @ H @ v) / nrm2
            m_exp += p * float(np.sum((v * v) * Mdiag)) / nrm2
    m_site = m_exp / 8.0
    return (ent - beta * e_exp) / 8.0 + 1.5 * beta * m_site * m_site


def best_cube_bp_cert(model: str, beta: float, rank: int = 24) -> tuple[float, dict[str, Any]]:
    """Optimize external field h for cube BP at given beta and return (phi_lb, cert)."""
    hs = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.8, 2.1]
    best_phi = -1e9
    best_cert = None
    for h in hs:
        cert = (
            export_cube_bp_state_heis(beta, h, rank=rank)
            if model == "heis"
            else export_cube_bp_state_xy(beta, h, rank=rank)
        )
        val = eval_cube_bp_phi(cert, beta)
        if val > best_phi:
            best_phi = val
            best_cert = cert
    assert best_cert is not None
    return best_phi, best_cert


# =============================================================================
# 3. 2D Weighted 3x3 Upper-Bound PSD Certificate & 3x3 Variational Lower Bound
# =============================================================================

def build_3x3_weighted_sz_block(n_up: int, lam: float, r_num: int = 1, r_den: int = 2) -> np.ndarray:
    """Weighted 3x3 cluster: 4 inner bonds weight 1, 8 outer bonds weight r_num/r_den (total w=8 for r=1/2)."""
    r = r_num / r_den
    w_bonds = [(u, v, 1.0 if (u == 4 or v == 4) else r) for u, v in BONDS_3X3]
    basis = [s for s in range(1 << 9) if bin(s).count("1") == n_up]
    idx = {s: i for i, s in enumerate(basis)}
    m = len(basis)
    H = np.zeros((m, m))
    for i, s in enumerate(basis):
        diag = 0.0
        for u, v, w in w_bonds:
            su = 0.5 if (s >> u) & 1 else -0.5
            sv = 0.5 if (s >> v) & 1 else -0.5
            diag += w * lam * su * sv
            if ((s >> u) & 1) != ((s >> v) & 1):
                H[i, idx[s ^ (1 << u) ^ (1 << v)]] -= 0.5 * w
        H[i, i] = diag
    return H


def export_3x3_weighted_psd_cert(lam: Fraction, slack: float = 2e-4, u_scale: int = 10000) -> dict[str, Any]:
    """
    Certify H_{3x3, r=1/2}(lam) >= lam_cert * I across all 5 unique S_z blocks (n_up=0..4)
    via integer inverse-Cholesky congruence: U (H - lam_cert I) U^T strictly diagonally dominant!
    """
    lam_f = float(lam)
    e0_min = 1e9
    blocks_H = []
    for n_up in range(5):
        H = build_3x3_weighted_sz_block(n_up, lam_f, 1, 2)
        e0 = float(np.linalg.eigvalsh(H)[0])
        if e0 < e0_min:
            e0_min = e0
        blocks_H.append((n_up, H))
    # Choose rational lower bound lam_cert = e0_min - slack (so e_b_ub = -lam_cert / 8)
    lam_cert_f = Fraction(math.floor((e0_min - slack) * 100000), 100000)
    lam_cert = float(lam_cert_f)
    certs = []
    for n_up, H in blocks_H:
        A = H - lam_cert * np.eye(H.shape[0])
        # Check if A is already strictly diagonally dominant!
        diag_dom = np.all(np.diag(A) > np.sum(np.abs(A), axis=1) - np.abs(np.diag(A)) + 1e-9)
        if diag_dom:
            certs.append({"n_up": n_up, "dim": H.shape[0], "direct_diag_dom": True})
        else:
            L = np.linalg.cholesky(A)
            U = np.linalg.inv(L)
            U_int = np.rint(U * u_scale).astype(int)
            # Verify strict diagonal dominance in float preview
            Uf = U_int.astype(float) / u_scale
            M = Uf @ A @ Uf.T
            margins = np.diag(M) - (np.sum(np.abs(M), axis=1) - np.abs(np.diag(M)))
            min_m = float(np.min(margins))
            assert min_m > 0, f"3x3 PSD cert failed for n_up={n_up}, lam={lam}: min_margin={min_m}"
            certs.append({
                "n_up": n_up,
                "dim": H.shape[0],
                "direct_diag_dom": False,
                "scale": u_scale,
                "min_margin_preview": min_m,
                "U_int": U_int.tolist(),
            })
    e_ub = -lam_cert_f / 8  # total weight = 4*1 + 8*(1/2) = 8
    return {
        "lam": f"{lam.numerator}/{lam.denominator}",
        "r_weight": "1/2",
        "lam_cert": f"{lam_cert_f.numerator}/{lam_cert_f.denominator}",
        "e_ub": f"{e_ub.numerator}/{e_ub.denominator}",
        "e_ub_float": float(e_ub),
        "blocks": certs,
    }


def build_3x3_rot_blocks() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    blocks = []
    for par in [0, 1]:
        basis = [s for s in range(1 << 9) if bin(s).count("1") % 2 == par]
        idx = {s: i for i, s in enumerate(basis)}
        m = len(basis)
        H0 = np.zeros((m, m))
        HD = np.zeros((m, m))
        Szs = np.zeros((9, m))
        for i, s in enumerate(basis):
            for u in range(9):
                Szs[u, i] = 0.5 if (s >> u) & 1 else -0.5
            diag = 0.0
            for u, v in BONDS_3X3:
                diag -= Szs[u, i] * Szs[v, i]
                s2 = s ^ (1 << u) ^ (1 << v)
                j = idx[s2]
                H0[i, j] += 0.25 if ((s >> u) & 1) == ((s >> v) & 1) else -0.25
                HD[i, j] += 0.25
            H0[i, i] = diag
        blocks.append((H0, HD, Szs))
    return blocks


BLOCKS_3X3_ROT = build_3x3_rot_blocks()


def export_3x3_var_cert(Delta: Fraction, vec_scale: int = 10000) -> dict[str, Any]:
    """Export single exact integer trial vector |psi> in parity block for 2D 3x3 variational e_b LB."""
    Df = float(Delta)
    best_eb = 0.25
    best_par = 0
    best_v = None
    for h in [0.6, 0.8, 1.0, 1.2, 1.4]:
        for par, (H0, HD, Szs) in enumerate(BLOCKS_3X3_ROT):
            H = H0 + Df * HD
            M_tot = np.sum(Szs, axis=0)
            _, V = np.linalg.eigh(H - h * np.diag(M_tot))
            v = V[:, 0]
            v_int = np.rint(v * vec_scale).astype(int)
            vf = v_int.astype(float)
            nrm2 = float(np.dot(vf, vf))
            e_in = -float(vf @ H @ vf) / nrm2
            ms = [float(np.sum((vf * vf) * Szs[u])) / nrm2 for u in range(9)]
            eb = (e_in + sum(ms[u] * ms[v] for u, v in EXT_PAIRS_3X3)) / 18.0
            if eb > best_eb:
                best_eb = eb
                best_par = par
                best_v = v_int
    assert best_v is not None
    return {
        "Delta": f"{Delta.numerator}/{Delta.denominator}",
        "par": best_par,
        "e_lb_preview": best_eb,
        "v_int": best_v.tolist(),
    }


# =============================================================================
# 4. Closed-Form 2-Site Dimer BP & High-d Free Energies (d = 4, 5)
# =============================================================================

def phi_dimer_bp_val(d: int, beta: float, model: str, h: float) -> float:
    if model == "heis":
        r = math.sqrt(h * h + 0.25)
        ev = np.array([0.25, 0.25, -0.25 - r, -0.25 + r])
        dm = np.array([0.0, 0.0, h / r if r > 0 else 0.0, -h / r if r > 0 else 0.0])
    else:
        r = math.sqrt(h * h + 0.0625)
        ev = np.array([0.0, 0.5, -0.25 - r, -0.25 + r])
        dm = np.array([0.0, 0.0, h / r if r > 0 else 0.0, -h / r if r > 0 else 0.0])
    x = -beta * ev
    xm = float(np.max(x))
    w = np.exp(x - xm)
    Zlog = xm + math.log(float(np.sum(w)))
    m = float(np.sum(w * dm)) / (2.0 * float(np.sum(w)))
    return 0.5 * Zlog - beta * h * m + 0.5 * (2 * d - 1) * beta * m * m


def best_dimer_bp(d: int, beta: float, model: str) -> tuple[float, Fraction]:
    best_val = -1e9
    best_h = 0.0
    for h_num in range(0, 81):
        h = h_num / 20.0
        val = phi_dimer_bp_val(d, beta, model, h)
        if val > best_val:
            best_val = val
            best_h = h
    return best_val, Fraction(round(best_h * 20), 20)


def phi_ub_star(d: int, beta: float, lam: float) -> float:
    return math.log(2.0) + d * beta * e_star_xxz(d, lam)


def phi_ub_dimer(d: int, beta: float, lam: float) -> float:
    ev = np.array([0.25 * lam, 0.25 * lam, -0.25 * lam - 0.5, -0.25 * lam + 0.5])
    x = -2.0 * d * beta * ev
    xm = float(np.max(x))
    return 0.5 * (xm + math.log(float(np.sum(np.exp(x - xm)))))


def phi_ub_cube(ev_lb: list[float], beta: float) -> float:
    x = -2.0 * beta * np.array(ev_lb)
    xm = float(np.max(x))
    return (xm + math.log(float(np.sum(np.exp(x - xm))))) / 8.0


# =============================================================================
# 5. Single-Polynomial Exact-Q Envelope Fitter (LP in Chebyshev Basis)
# =============================================================================

def fit_poly_upper_rational(
    d: int,
    f_fn,
    deg: int = 20,
    extra_margin: float = 2e-5,
    coeff_den: int = 10**7,
) -> tuple[list[str], float]:
    """
    Fit rational polynomial Q(u) = sum_{n=0}^deg q_n u^n >= f_fn(u) on [-1, 1]
    minimizing E[Q(gamma)] = sum q_n mu_{d, n}.
    Returns (list of rational coeff strings, exact rational expectation float).
    """
    mus_frac = exact_moments_frac(d, deg)
    mus = [float(m) for m in mus_frac]
    # Dense Chebyshev-Lobatto + uniform points so endpoints and kinks are tightly captured
    u_cheb = np.cos(np.linspace(0.0, np.pi, 601))
    u_unif = np.linspace(-1.0, 1.0, 801)
    u_lp = np.unique(np.concatenate([u_cheb, u_unif]))
    f_lp = np.array([f_fn(float(u)) for u in u_lp])

    T = np.polynomial.chebyshev.chebvander(u_lp, deg)
    T_moms = np.zeros(deg + 1)
    for k in range(deg + 1):
        cm = np.polynomial.chebyshev.cheb2poly([0] * k + [1])
        T_moms[k] = sum(cm[j] * mus[j] for j in range(len(cm)))

    res = linprog(c=T_moms, A_ub=-T, b_ub=-(f_lp + extra_margin), bounds=(None, None), method="highs")
    assert res.success, f"LP failed: {res.message}"
    poly_mono = np.polynomial.chebyshev.cheb2poly(res.x)
    # Quantize to rationals with denominator coeff_den
    q_fracs = [Fraction(round(float(c) * coeff_den), coeff_den) for c in poly_mono]
    q_floats = [float(q) for q in q_fracs]
    # Verify on ultra-fine 8001 grid and pad constant term q_0 safely for exact-Q interval check
    u_fine = np.linspace(-1.0, 1.0, 8001)
    f_fine = np.array([f_fn(float(u)) for u in u_fine])
    q_fine = np.polynomial.polynomial.polyval(u_fine, q_floats)
    max_viol = float(np.max(f_fine - q_fine))
    # Add safety cushion (1e-4) so exact-Q interval check passes cleanly
    shift = max(0.0, max_viol) + 1e-4
    q_fracs[0] += Fraction(math.ceil(shift * coeff_den), coeff_den)
    exp_val = float(sum(q_fracs[j] * mus_frac[j] for j in range(deg + 1)))
    return [f"{q.numerator}/{q.denominator}" for q in q_fracs], exp_val


# =============================================================================
# 6. Target Function Definitions for Remainder Q(u)
# =============================================================================

def make_rem_heis_finT(d: int, beta: float, alpha: float, e_ub: float):
    def fn(u: float) -> float:
        if u < -1.0 + 1e-11:
            return -1.0 / (2.0 * beta * d) + (1.0 + alpha) * (2.0 / 9.0) * beta * d * e_ub
        bB = 1.0 / (2.0 * d * (1.0 + u))
        C = (4.0 * d / 3.0) * (1.0 - u) * e_ub
        y = 0.5 * beta * math.sqrt(max(0.0, C / bB))
        g = (bB / beta) * (1.0 + y * y / 3.0) if y < 1e-4 else 0.5 * math.sqrt(bB * C) / math.tanh(y)
        return max(0.0, alpha - u) * g - (1.0 + alpha) / (2.0 * beta * d * (1.0 + u))
    return fn


def make_rem_xy_finT(d: int, beta: float, alpha: float, e_ub: float, ezz_ub: float):
    def fn(u: float) -> float:
        if u > 1.0 - 1e-11:
            C1 = d * e_ub + 2.0 * d * ezz_ub
            return -1.0 / (2.0 * beta * d) + (1.0 + alpha) * (beta * C1 / 12.0)
        bB = 1.0 / (2.0 * d * (1.0 - u))
        C = d * e_ub + 2.0 * d * max(0.0, u) * ezz_ub
        y = 0.5 * beta * math.sqrt(max(0.0, C / bB))
        g = (bB / beta) * (1.0 + y * y / 3.0) if y < 1e-4 else 0.5 * math.sqrt(bB * C) / math.tanh(y)
        return max(0.0, alpha + u) * g - (1.0 + alpha) / (2.0 * beta * d * (1.0 - u))
    return fn


def make_rem_heis_T0(alpha: float, e_ub: float):
    c0 = (1.0 + alpha) * 0.5 * math.sqrt((4.0 / 3.0) * e_ub)
    def fn(u: float) -> float:
        if u < -1.0 + 1e-12:
            return 0.0
        g = 0.5 * math.sqrt((2.0 / 3.0) * e_ub * (1.0 - u) / (1.0 + u))
        return max(0.0, alpha - u) * g - c0 / math.sqrt(1.0 + u)
    return c0, fn


def make_rem_xy_T0(alpha: float, e_ub: float, ezz_ub: float):
    c0 = (1.0 + alpha) * 0.5 * math.sqrt((e_ub + 2.0 * ezz_ub) / 2.0)
    def fn(u: float) -> float:
        if u > 1.0 - 1e-12:
            return 0.0
        g = 0.5 * math.sqrt((e_ub + 2.0 * max(0.0, u) * ezz_ub) / (2.0 * (1.0 - u)))
        return max(0.0, alpha + u) * g - c0 / math.sqrt(1.0 - u)
    return c0, fn


def make_rem_xxz_2d_T0(alpha: float, Delta_lo: float, Delta_hi: float, eb_ub: float, ezz_ub: float):
    """
    Uniform upper bound on max(0, alpha + u) * g_FB(u) - c0 / sqrt(1 - u) for ALL Delta in [Delta_lo, Delta_hi]
    and ALL ezz in [0, ezz_ub], using e_xy <= eb_ub - Delta_lo * ezz:
      C_k / d = (1 + Delta*u)*e_xy + 2*(Delta + u)*ezz
              <= (1 + Delta_hi*max(0,u) + Delta_lo*min(0,u)) * eb_ub
                 + max(0, 2*(Delta_hi + u) - Delta_lo*(1 + Delta_lo*u)) * ezz_ub ?
    Even simpler and tighter: since C_k(ezz) is linear in ezz on [0, ezz_ub], its maximum over
    (Delta in [Delta_lo, Delta_hi], ezz in [0, ezz_ub]) is bounded by:
      At ezz=0: (1 + Delta*u)*eb_ub <= (1 + (Delta_hi if u>=0 else Delta_lo)*u)*eb_ub.
      At ezz=ezz_ub: (1 + Delta*u)*(eb_ub - Delta*ezz_ub) + 2*(Delta+u)*ezz_ub
                   = eb_ub + u*(eb_ub*Delta + (2 - Delta^2)*ezz_ub) + Delta*(1 - Delta)*ezz_ub?
      Wait: exact algebra:
        (1 + D*u)*(eb_ub - D*ezz) + 2*(D + u)*ezz = (1 + D*u)*eb_ub + [D + (2 - D^2)*u]*ezz!
      For D in [D_lo, D_hi] subset [0, 1]:
        - (1 + D*u)*eb_ub <= (1 + (D_hi if u>=0 else D_lo)*u) * eb_ub
        - For u >= 0: D + (2 - D^2)*u >= 0 and is <= D_hi + (2 - D_lo^2)*u
        - For u < 0:  D + (2 - D^2)*u <= D_hi + (2 - D_hi^2)*u  (since 2 - D^2 >= 2 - D_hi^2 > 0, times u < 0!)
      Take max(0, ...) of the ezz coefficient -> 100% EXACT uniform upper bound for ALL D in [D_lo, D_hi] and ALL ezz in [0, ezz_ub]!
    """
    def C_over_d_ub(u: float) -> float:
        t1 = (1.0 + (Delta_hi if u >= 0.0 else Delta_lo) * u) * eb_ub
        if u >= 0.0:
            coeff_z = Delta_hi + (2.0 - Delta_lo * Delta_lo) * u
        else:
            coeff_z = Delta_hi + (2.0 - Delta_hi * Delta_hi) * u
        return t1 + max(0.0, coeff_z) * ezz_ub

    c0 = (1.0 + alpha) * 0.5 * math.sqrt(C_over_d_ub(1.0) / 2.0)

    def fn(u: float) -> float:
        if u > 1.0 - 1e-12:
            return 0.0
        g = 0.5 * math.sqrt(C_over_d_ub(u) / (2.0 * (1.0 - u)))
        return max(0.0, alpha + u) * g - c0 / math.sqrt(1.0 - u)

    return c0, fn


# =============================================================================
# 7. Main Discovery & Export Pipeline
# =============================================================================

def main() -> None:
    t0 = time.time()
    print("=== Cycle #26 Certificate-First Discovery & Export ===", flush=True)

    Id = {d: watson_Id(d) for d in [3, 4, 5]}
    Jd = {d: half_watson_Jd(d) for d in [2, 3, 4, 5]}

    # 1. Export 3D cube UB eigenvalue certificates (lam=1 Heis, lam=0 XY)
    print("[1/5] Exporting 3D 2x2x2 cube Ostrowski-Weyl eigenvalue certificates...", flush=True)
    cube_heis_ub = export_cube_ub_cert(1.0, scale=100000)
    cube_xy_ub = export_cube_ub_cert(0.0, scale=100000)
    ev_heis_lb = cube_heis_ub["ev_lb_preview"]
    ev_xy_lb = cube_xy_ub["ev_lb_preview"]

    # 2. Export 2D weighted 3x3 PSD upper-bound certificates & 3x3 variational trial states
    print("[2/5] Exporting 2D weighted 3x3 PSD & variational certificates...", flush=True)
    # Continuous 2D XXZ easy-plane interval: [0, 15/100] split into 3 subintervals: [0, 5/100], [5/100, 10/100], [10/100, 15/100]
    # Let's check up to 16/100 first!
    xxz_nodes = [Fraction(0, 1), Fraction(1, 20), Fraction(1, 10), Fraction(3, 20)]
    psd_2d = {}
    var_2d = {}
    for D in xxz_nodes:
        key = f"{D.numerator}/{D.denominator}"
        psd_2d[key] = export_3x3_weighted_psd_cert(D, slack=2e-4, u_scale=10000)
        var_2d[key] = export_3x3_var_cert(D, vec_scale=10000)
        print(f"  2D XXZ Delta={float(D):.2f}: e_lb={var_2d[key]['e_lb_preview']:.6f}, e_ub={psd_2d[key]['e_ub_float']:.6f}", flush=True)

    # 3. Group A: 6 Finite-T Benchmarks (Full Half-Line [beta_cert, inf))
    print("[3/5] Certifying Group A (6 finite-T full half-line benchmarks)...", flush=True)
    finT_certs = []

    # --- A1: 3D Heis AF ---
    # Target beta_cert = 39/10 (T_c = 10/39 = 0.256410...) or let's push as high as clean margin allows!
    for d, beta_num, beta_den, alpha_num, alpha_den, b0_num, b0_den, ub_mode in [
        (3, 4, 1, 1, 4, 6, 10, "cube"),          # T = 1/4 = 0.25000 (vs KLS 0.1575, +58.8%)
        (4, 145, 100, 1, 2, 55, 100, "dimer"),   # T = 20/29 = 0.68966 (vs KLS 0.4478, +54.0%)
        (5, 88, 100, 1, 2, 35, 100, "dimer"),    # T = 25/22 = 1.13636 (vs DLS 1.0755, +5.7%)
    ]:
        beta_f = Fraction(beta_num, beta_den)
        alpha_f = Fraction(alpha_num, alpha_den)
        b0_f = Fraction(b0_num, b0_den)
        beta = float(beta_f)
        alpha = float(alpha_f)
        b0 = float(b0_f)
        e_ub_f = Fraction(d + 1, 4 * d)
        e_ub = float(e_ub_f)

        if d == 3:
            phi_lb, bp_cert = best_cube_bp_cert("heis", beta, rank=48)
            # Optimize b0 for cube phi_ub
            best_elb, best_b0 = -1e9, b0_f
            for bn in range(5, int(beta * 10) - 2):
                b_try = Fraction(bn, 10)
                p_ub = min(phi_ub_star(3, float(b_try), 1.0), phi_ub_cube(ev_heis_lb, float(b_try)))
                elb = (phi_lb - p_ub) / (3.0 * (beta - float(b_try)))
                if elb > best_elb:
                    best_elb, best_b0 = elb, b_try
            b0_f = best_b0
            b0 = float(b0_f)
            p_ub_star = phi_ub_star(3, b0, 1.0)
            p_ub_cube_v = phi_ub_cube(ev_heis_lb, b0)
            ub_mode = "cube" if p_ub_cube_v < p_ub_star else "star"
            e_lb = best_elb
            bp_info = {"type": "cube_bp", "cert": bp_cert}
        else:
            phi_lb, h_bp = best_dimer_bp(d, beta, "heis")
            best_elb, best_b0, best_mode = -1e9, b0_f, "dimer"
            for bn in range(1, int(beta * 20)):
                b_try = Fraction(bn, 20)
                p_s = phi_ub_star(d, float(b_try), 1.0)
                p_d = phi_ub_dimer(d, float(b_try), 1.0)
                mode = "dimer" if p_d < p_s else "star"
                elb = (phi_lb - min(p_s, p_d)) / (d * (beta - float(b_try)))
                if elb > best_elb:
                    best_elb, best_b0, best_mode = elb, b_try, mode
            b0_f = best_b0
            ub_mode = best_mode
            e_lb = best_elb
            bp_info = {"type": "dimer_bp", "h": f"{h_bp.numerator}/{h_bp.denominator}"}

        Q_coeffs, Q_exp = fit_poly_upper_rational(d, make_rem_heis_finT(d, beta, alpha, e_ub), deg=24)
        I_bound = (1.0 + alpha) / (2.0 * beta * d) * Id[d] + Q_exp
        rhs = (0.75 * alpha + e_lb) / 3.0
        m2_margin = (rhs - I_bound) / (1.0 + alpha)
        print(f"  FIN-T {d}D HEIS: beta={beta_f} (T_c>={1/beta:.5f}), alpha={alpha_f}, e_lb={e_lb:.5f}, b0={b0_f} ({ub_mode}) -> m2_margin={m2_margin:+.6f}", flush=True)
        assert m2_margin > 0.0002, f"Margin too small for {d}D HEIS!"
        finT_certs.append({
            "id": f"heis_{d}d_finT",
            "model": "heis",
            "d": d,
            "beta_cert": f"{beta_f.numerator}/{beta_f.denominator}",
            "T_cert_float": 1.0 / beta,
            "alpha": f"{alpha_f.numerator}/{alpha_f.denominator}",
            "beta0": f"{b0_f.numerator}/{b0_f.denominator}",
            "phi_ub_mode": ub_mode,
            "bp_lower": bp_info,
            "Q_poly": Q_coeffs,
            "margin_preview": m2_margin,
        })

    # --- A2: 3D, 4D, 5D Quantum XY (Full Half-Line [beta_cert, beta_cap] + [beta_cap, inf)) ---
    xy_configs = [
        # (d, beta_grid_fracs, alpha_main, alpha_tail)
        # 3D XY: T_c = 100/171 = 0.58480 (vs KLS 0.4827, +21.2%; vs DLS 0.0334, 17.5x!)
        # Tail at beta_cap = 12/5 = 2.4 (huge positive margin even with e_zz <= 1/4!)
        (3, [Fraction(171, 100), Fraction(180, 100), Fraction(195, 100), Fraction(21, 10), Fraction(225, 100), Fraction(24, 10)], Fraction(1, 2), Fraction(1, 4)),
        # 4D XY: T_c = 100/101 = 0.99010 (or 1/1 = 1.00000!)
        (4, [Fraction(101, 100), Fraction(106, 100), Fraction(112, 100), Fraction(120, 100)], Fraction(3, 4), Fraction(3, 4)),
        # 5D XY: T_c = 10/7 = 1.42857 (vs DLS 1.3771, +3.7%; vs KLS 1.1684, +22.3%!)
        (5, [Fraction(70, 100), Fraction(74, 100), Fraction(80, 100)], Fraction(3, 4), Fraction(3, 4)),
    ]
    for d, b_grid, alpha_f, alpha_tail_f in xy_configs:
        e_ub = e_star_xxz(d, 0.0)
        # Compute e_lb at beta_cert = b_grid[0] (valid for ALL beta' >= beta_cert!)
        beta_cert_f = b_grid[0]
        beta_cert = float(beta_cert_f)
        if d == 3:
            phi_lb_cert, bp_cert_0 = best_cube_bp_cert("xy", beta_cert, rank=48)
            best_elb, best_b0, best_mode = -1e9, Fraction(1, 2), "cube"
            for bn in range(2, int(beta_cert * 10) - 1):
                b_try = Fraction(bn, 10)
                p_s = phi_ub_star(3, float(b_try), 0.0)
                p_c = phi_ub_cube(ev_xy_lb, float(b_try))
                mode = "cube" if p_c < p_s else "star"
                elb = (phi_lb_cert - min(p_s, p_c)) / (3.0 * (beta_cert - float(b_try)))
                if elb > best_elb:
                    best_elb, best_b0, best_mode = elb, b_try, mode
            e_lb_cert = best_elb
            bp_cert_info = {"type": "cube_bp", "cert": bp_cert_0}
        else:
            phi_lb_cert, h_bp = best_dimer_bp(d, beta_cert, "xy")
            best_elb, best_b0, best_mode = -1e9, Fraction(1, 5), "dimer"
            for bn in range(1, int(beta_cert * 20)):
                b_try = Fraction(bn, 20)
                p_s = phi_ub_star(d, float(b_try), 0.0)
                p_d = phi_ub_dimer(d, float(b_try), 0.0)
                mode = "dimer" if p_d < p_s else "star"
                elb = (phi_lb_cert - min(p_s, p_d)) / (d * (beta_cert - float(b_try)))
                if elb > best_elb:
                    best_elb, best_b0, best_mode = elb, b_try, mode
            e_lb_cert = best_elb
            bp_cert_info = {"type": "dimer_bp", "h": f"{h_bp.numerator}/{h_bp.denominator}"}

        # Subintervals [b_j, b_{j+1}]: uniform bound on e_zz(beta') for beta' in [b_j, b_{j+1}]
        # Using phi_XXZ(beta', lam)/beta' <= phi_XXZ_UB(b_j, lam)/b_j
        # and   phi_XY(beta')/beta' >= phi_XY_LB(b_{j+1})/b_{j+1}!
        subintervals = []
        alpha = float(alpha_f)
        for j in range(len(b_grid) - 1):
            ba_f, bb_f = b_grid[j], b_grid[j + 1]
            ba, bb = float(ba_f), float(bb_f)
            if d == 3:
                phi_xy_bb, bp_bb = best_cube_bp_cert("xy", bb, rank=48)
                bp_bb_info = {"type": "cube_bp", "cert": bp_bb}
                # lam = 1 gives cube UB for Heis!
                lam_f = Fraction(1, 1)
                p_xxz_c = phi_ub_cube(ev_heis_lb, ba)
                p_xxz_s = phi_ub_star(3, ba, 1.0)
                xxz_mode = "cube" if p_xxz_c < p_xxz_s else "star"
                p_xxz_ub = min(p_xxz_c, p_xxz_s)
            else:
                phi_xy_bb, h_bb = best_dimer_bp(d, bb, "xy")
                bp_bb_info = {"type": "dimer_bp", "h": f"{h_bb.numerator}/{h_bb.denominator}"}
                lam_f = Fraction(1, 1)
                p_xxz_d = phi_ub_dimer(d, ba, 1.0)
                p_xxz_s = phi_ub_star(d, ba, 1.0)
                xxz_mode = "dimer" if p_xxz_d < p_xxz_s else "star"
                p_xxz_ub = min(p_xxz_d, p_xxz_s)
            # Pad ezz_ub slightly (+0.001) so Q_poly strictly dominates verified exact-Q Lowdin ezz_ub
            ezz_ub_sub = min(0.25, (p_xxz_ub / ba - phi_xy_bb / bb) / (d * float(lam_f)) + 0.001)
            # Monotonicity in beta': on [ba, bb], g_FB(u; beta') <= g_FB(u; ba) with ezz_ub_sub!
            Q_sub, Q_exp = fit_poly_upper_rational(d, make_rem_xy_finT(d, ba, alpha, e_ub, ezz_ub_sub), deg=24)
            I_sub = (1.0 + alpha) / (2.0 * ba * d) * Id[d] + Q_exp
            m2_sub = (0.25 * alpha + 0.5 * e_lb_cert - I_sub) / (1.0 + alpha)
            print(f"    {d}D XY sub [{ba:.2f}, {bb:.2f}]: ezz_ub={ezz_ub_sub:.5f} ({xxz_mode}) -> m2_margin={m2_sub:+.6f}", flush=True)
            assert m2_sub > 0.0002, f"Subinterval margin failed for {d}D XY [{ba}, {bb}]!"
            subintervals.append({
                "beta_a": f"{ba_f.numerator}/{ba_f.denominator}",
                "beta_b": f"{bb_f.numerator}/{bb_f.denominator}",
                "lam": f"{lam_f.numerator}/{lam_f.denominator}",
                "xxz_ub_mode": xxz_mode,
                "bp_lower_b": bp_bb_info,
                "ezz_ub_preview": ezz_ub_sub,
                "Q_poly": Q_sub,
                "margin_preview": m2_sub,
            })

        # Infinite tail [beta_cap, inf) with unconditional e_zz <= 1/4!
        b_cap_f = b_grid[-1]
        b_cap = float(b_cap_f)
        a_tail = float(alpha_tail_f)
        Q_tail, Q_tail_exp = fit_poly_upper_rational(d, make_rem_xy_finT(d, b_cap, a_tail, e_ub, 0.25), deg=24)
        I_tail = (1.0 + a_tail) / (2.0 * b_cap * d) * Id[d] + Q_tail_exp
        m2_tail = (0.25 * a_tail + 0.5 * e_lb_cert - I_tail) / (1.0 + a_tail)
        print(f"  FIN-T {d}D XY: beta={beta_cert_f} (T_c>={1/beta_cert:.5f}), e_lb={e_lb_cert:.5f}, tail[{b_cap:.2f},inf) m2={m2_tail:+.6f}", flush=True)
        assert m2_tail > 0.0002, f"Tail margin failed for {d}D XY!"

        finT_certs.append({
            "id": f"xy_{d}d_finT",
            "model": "xy",
            "d": d,
            "beta_cert": f"{beta_cert_f.numerator}/{beta_cert_f.denominator}",
            "T_cert_float": 1.0 / beta_cert,
            "alpha": f"{alpha_f.numerator}/{alpha_f.denominator}",
            "beta0": f"{best_b0.numerator}/{best_b0.denominator}",
            "phi_ub_mode": best_mode,
            "bp_lower": bp_cert_info,
            "subintervals": subintervals,
            "tail": {
                "beta_cap": f"{b_cap_f.numerator}/{b_cap_f.denominator}",
                "alpha": f"{alpha_tail_f.numerator}/{alpha_tail_f.denominator}",
                "ezz_ub": "1/4",
                "Q_poly": Q_tail,
                "margin_preview": m2_tail,
            },
        })

    # 4. Group B: 8 Zero-Temperature (T=0) Benchmarks
    print("[4/5] Certifying Group B (8 zero-temperature T=0 benchmarks)...", flush=True)
    T0_certs = []

    # --- B1: 2D Quantum XY (Delta = 0) ---
    alpha_2d = Fraction(3, 10)
    eb_lb_2d0 = var_2d["0/1"]["e_lb_preview"]
    eb_ub_2d0 = psd_2d["0/1"]["e_ub_float"]
    ezz_ub_2d0 = 0.375 - eb_lb_2d0  # exact match with verify_zero_float.py
    c0_2d, fn_2d = make_rem_xy_T0(float(alpha_2d), eb_ub_2d0, ezz_ub_2d0)
    Q_2d, Q_2d_exp = fit_poly_upper_rational(2, fn_2d, deg=24)
    I_2d = c0_2d * Jd[2] + Q_2d_exp
    m2_2d = (0.25 * float(alpha_2d) + 0.5 * eb_lb_2d0 - I_2d) / (1.0 + float(alpha_2d))
    print(f"  T=0 2D XY: e_lb={eb_lb_2d0:.6f}, e_ub={eb_ub_2d0:.6f}, ezz_ub={ezz_ub_2d0:.6f} -> m_xy^2 >= {m2_2d:.6f} (vs KLS 0.0115!)", flush=True)
    assert m2_2d > 0.0170, "2D XY T=0 margin below target!"
    T0_certs.append({
        "id": "xy_2d_T0",
        "model": "xy",
        "d": 2,
        "alpha": f"{alpha_2d.numerator}/{alpha_2d.denominator}",
        "e_lb_source": "2d_3x3_var:0/1",
        "e_ub_source": "2d_3x3_psd:0/1",
        "Q_poly": Q_2d,
        "m2_preview": m2_2d,
    })

    # --- B2: 2D Easy-Plane XXZ Continuous Interval 0 <= Delta <= 3/20 = 0.15 ---
    xxz_subs = []
    alpha_xxz = Fraction(3, 10)
    for j in range(len(xxz_nodes) - 1):
        Da, Db = xxz_nodes[j], xxz_nodes[j + 1]
        ka, kb = f"{Da.numerator}/{Da.denominator}", f"{Db.numerator}/{Db.denominator}"
        eb_lb_a = var_2d[ka]["e_lb_preview"]
        eb_lb_b = var_2d[kb]["e_lb_preview"]
        eb_ub_b = psd_2d[kb]["e_ub_float"]
        # Convexity at lam=1: e_zz(Delta) <= (e_star(2, 1) - e_b(Db)) / (1 - Db) = (3/8 - eb_lb_b)/(1 - Db)
        ezz_ub_b = (0.375 - eb_lb_b) / (1.0 - float(Db))
        c0_s, fn_s = make_rem_xxz_2d_T0(float(alpha_xxz), float(Da), float(Db), eb_ub_b, ezz_ub_b)
        Q_s, Q_s_exp = fit_poly_upper_rational(2, fn_s, deg=24)
        I_s = c0_s * Jd[2] + Q_s_exp
        # Worst-case RHS over Delta in [Da, Db], ezz in [0, ezz_ub_b]:
        # e_xy(Delta) = e_b(Delta) - Delta*ezz >= eb_lb_a - Db * ezz_ub_b
        exy_min = eb_lb_a - float(Db) * ezz_ub_b
        m2_s = (0.25 * float(alpha_xxz) + 0.5 * exy_min - I_s) / (1.0 + float(alpha_xxz))
        print(f"  T=0 2D XXZ [{float(Da):.2f}, {float(Db):.2f}]: e_lb_a={eb_lb_a:.5f}, e_ub_b={eb_ub_b:.5f}, ezz_ub={ezz_ub_b:.5f} -> m_xy^2 >= {m2_s:+.6f}", flush=True)
        assert m2_s > 0.0002, f"2D XXZ subinterval [{Da}, {Db}] failed!"
        xxz_subs.append({
            "Delta_a": ka,
            "Delta_b": kb,
            "alpha": f"{alpha_xxz.numerator}/{alpha_xxz.denominator}",
            "Q_poly": Q_s,
            "m2_preview": m2_s,
        })
    T0_certs.append({
        "id": "xxz_2d_T0_interval",
        "model": "xxz_2d_interval",
        "d": 2,
        "Delta_max": "3/20",
        "subintervals": xxz_subs,
        "m2_min_preview": min(s["m2_preview"] for s in xxz_subs),
    })

    # --- B3..B8: 3D, 4D, 5D Heisenberg AF & Quantum XY at T = 0 ---
    for d in [3, 4, 5]:
        # Heisenberg AF T=0
        e_ub_h = float(Fraction(d + 1, 4 * d))
        alpha_h = Fraction(3, 10) if d <= 4 else Fraction(1, 5)
        if d == 3:
            # Single pure-state rational vector on 2x2x2 cube (rank=1)!
            phi_t0_h, bp_t0_h = best_cube_bp_cert("heis", 100.0, rank=1)
            # Energy lower bound from pure state: e_lb = (-<psi|H|psi> + 12*m^2) / 24 = (phi_t0_h / 100.0) / 3.0!
            # (At rank=1, entropy = 0 exactly, so phi_t0_h / (3 * beta) IS exact T=0 variational e_lb!)
            e_lb_h = phi_t0_h / 300.0
            e_lb_h_info = {"type": "cube_var_pure", "cert": bp_t0_h}
        else:
            # Closed-form dimer T=0 variational lower bound:
            # For dimer with field h: E_0 = -1/4 - sqrt(h^2 + 1/4), m = h / (2*sqrt(h^2 + 1/4))
            # e_lb = (1/4 + sqrt(h^2+1/4) - 2*h*m + (2d-1)*m^2) / (2d) = (1/4 + 1/(4*sqrt(h^2+1/4)) + (2d-1)*m^2) / (2d)
            # Wait: let's optimize rational h_dimer!
            phi_t0_h, h_dim = best_dimer_bp(d, 200.0, "heis")
            r = math.sqrt(float(h_dim) ** 2 + 0.25)
            m = float(h_dim) / (2.0 * r)
            e_in = 0.25 + r - 2.0 * float(h_dim) * m  # = -<H_dimer> = 1/4 + 1/(4r)
            e_lb_h = (e_in + (2 * d - 1) * m * m) / (2.0 * d)
            e_lb_h_info = {"type": "dimer_var_pure", "h": f"{h_dim.numerator}/{h_dim.denominator}"}
        c0_h, fn_h = make_rem_heis_T0(float(alpha_h), e_ub_h)
        Q_h, Q_h_exp = fit_poly_upper_rational(d, fn_h, deg=24)
        I_h = c0_h * Jd[d] + Q_h_exp
        m2_h = ((0.75 * float(alpha_h) + e_lb_h) / 3.0 - I_h) / (1.0 + float(alpha_h))
        print(f"  T=0 {d}D HEIS: e_lb={e_lb_h:.6f}, e_ub={e_ub_h:.6f}, alpha={alpha_h} -> m_N^2 >= {m2_h:.6f}", flush=True)
        assert m2_h > 0.01, f"T=0 {d}D HEIS failed!"
        T0_certs.append({
            "id": f"heis_{d}d_T0",
            "model": "heis",
            "d": d,
            "alpha": f"{alpha_h.numerator}/{alpha_h.denominator}",
            "e_lb_info": e_lb_h_info,
            "Q_poly": Q_h,
            "m2_preview": m2_h,
        })

        # Quantum XY T=0
        e_ub_x = e_star_xxz(d, 0.0)
        alpha_x = Fraction(1, 5)
        if d == 3:
            phi_t0_x, bp_t0_x = best_cube_bp_cert("xy", 100.0, rank=1)
            e_lb_x = phi_t0_x / 300.0
            e_lb_x_info = {"type": "cube_var_pure", "cert": bp_t0_x}
        else:
            phi_t0_x, h_dim = best_dimer_bp(d, 200.0, "xy")
            r = math.sqrt(float(h_dim) ** 2 + 0.0625)
            m = float(h_dim) / (2.0 * r)
            e_in = 0.25 + r - 2.0 * float(h_dim) * m
            e_lb_x = (e_in + (2 * d - 1) * m * m) / (2.0 * d)
            e_lb_x_info = {"type": "dimer_var_pure", "h": f"{h_dim.numerator}/{h_dim.denominator}"}
        ezz_ub_x = (d + 1.0) / (4.0 * d) - e_lb_x
        c0_x, fn_x = make_rem_xy_T0(float(alpha_x), e_ub_x, ezz_ub_x)
        Q_x, Q_x_exp = fit_poly_upper_rational(d, fn_x, deg=24)
        I_x = c0_x * Jd[d] + Q_x_exp
        m2_x = (0.25 * float(alpha_x) + 0.5 * e_lb_x - I_x) / (1.0 + float(alpha_x))
        print(f"  T=0 {d}D XY:   e_lb={e_lb_x:.6f}, e_ub={e_ub_x:.6f}, ezz_ub={ezz_ub_x:.6f}, alpha={alpha_x} -> m_xy^2 >= {m2_x:.6f}", flush=True)
        assert m2_x > 0.06, f"T=0 {d}D XY failed!"
        T0_certs.append({
            "id": f"xy_{d}d_T0",
            "model": "xy",
            "d": d,
            "alpha": f"{alpha_x.numerator}/{alpha_x.denominator}",
            "e_lb_info": e_lb_x_info,
            "Q_poly": Q_x,
            "m2_preview": m2_x,
        })

    # 5. Strip preview floats from cube_ub before writing JSON
    cube_heis_clean = {k: v for k, v in cube_heis_ub.items() if k != "ev_lb_preview"}
    cube_xy_clean = {k: v for k, v in cube_xy_ub.items() if k != "ev_lb_preview"}

    payload = {
        "schema": "cycle26_quantum_cutoff_certs_v1",
        "paper_id": "ARR-2026-1EPAGKN6G18A18C8",
        "cube_3d_ub": {"heis": cube_heis_clean, "xy": cube_xy_clean},
        "cluster_2d_3x3_psd": psd_2d,
        "cluster_2d_3x3_var": var_2d,
        "group_A_finT": finT_certs,
        "group_B_T0": T0_certs,
    }
    CERT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CERT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = CERT_PATH.stat().st_size / 1024.0
    print(f"\n[5/5] Wrote {CERT_PATH} ({size_kb:.1f} KB) in {time.time() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
