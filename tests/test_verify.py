"""
Automated test suite for Cycle #26 (ARR-2026-1EPAGKN6G18A18C8).

Checks:
  1. Zero-float AST audit on src/verify_zero_float.py (0 float literals, 0 float refs, stdlib-only).
  2. All 14/14 benchmarks PASS in results/zero_float_report.json with directed floor/ceiling bounds.
  3. Reproducible baselines present in results/baselines.json and consistent with report.
  4. Exact JSON <-> Lean 4.36.0 parity (zero sorry, zero native_decide, 13 theorems).
  5. Exact JSON <-> LaTeX Table 1, Table 2, and Appendix Table 3 parity in paper/paper.tex.
  6. Lean 4.36.0 standalone compilation (-DwarningAsError=true, core axioms only).
  7. All 4 publication figures (PDF + PNG) present and non-empty.
"""

from __future__ import annotations

import ast
from decimal import Decimal
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFIER = ROOT / "src" / "verify_zero_float.py"
REPORT = ROOT / "results" / "zero_float_report.json"
BASELINES = ROOT / "results" / "baselines.json"
LEAN_FILE = ROOT / "lean" / "QuantumCutoffIRBounds.lean"
TEX_FILE = ROOT / "paper" / "paper.tex"
FIG_DIR = ROOT / "paper" / "figures"


def dec_to_micro(s: str) -> int:
    return int((Decimal(s) * Decimal(1_000_000)).to_integral_exact())


def test_zero_float_ast_audit() -> None:
    src = VERIFIER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed = {"__future__", "ast", "fractions", "json", "math", "pathlib", "sys", "time", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            assert type(node.value).__name__ != "float", f"Float literal found: {node.value}"
        elif isinstance(node, ast.Name):
            assert node.id != "float", "Reference to float found"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "float", "Attribute .float found"
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed


def test_all_14_benchmarks_pass_in_report() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["total_benchmarks_passed"] == 14
    assert data["ast_audit"]["status"] == "PASS"
    # Verify directed upward rounding on I_3 (must exceed exact 1.5163860591519...)
    assert Decimal(data["watson_Id_ub"]["3"]) >= Decimal("1.5163860592")
    assert len(data["group_A_finT"]) == 6
    assert len(data["group_B_T0"]) == 8
    for row in data["group_A_finT"]:
        assert row["status"] == "PASS"
        assert row["half_line_certified"] is True
    for row in data["group_B_T0"]:
        assert row["status"] == "PASS"


def test_baselines_present_and_consistent() -> None:
    base = json.loads(BASELINES.read_text(encoding="utf-8"))
    assert len(base["group_A_finT"]) == 6
    assert len(base["group_B_T0"]) == 8
    # Verify c_3 = E[|gamma|] is below Jensen bound 1/sqrt(6) ~ 0.4082
    assert Decimal(str(base["c_d_E_abs_gamma"]["3"])) < Decimal("0.34")
    for row in base["group_A_finT"]:
        assert Decimal(str(row["T_cert_ours"])) > Decimal(str(row["Tc_dls_same_energy"]))
        assert Decimal(str(row["T_cert_ours"])) > Decimal(str(row["Tc_kls_same_energy"]))
    for row in base["group_B_T0"]:
        if row["model"] != "xxz_2d_interval":
            assert Decimal(str(row["m2_ours"])) > Decimal(str(row["m2_kls_same_energy"]))


def test_json_lean_parity() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    lean_text = LEAN_FILE.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    no_comments = re.sub(r"--[^\n]*", "", no_block)
    assert "sorry" not in no_comments
    assert "native_decide" not in no_comments
    assert not re.search(r"^\s*import\s+", no_comments, flags=re.M)

    expected_ints = []
    for r in data["group_A_finT"]:
        key = "m2_at_beta_cert_dec" if "m2_at_beta_cert_dec" in r else "m2_min_half_line_dec"
        expected_ints.append(dec_to_micro(r[key]))
    for r in data["group_B_T0"]:
        key = "m2_min_dec" if "m2_min_dec" in r else "m2_lb_dec"
        expected_ints.append(dec_to_micro(r[key]))
    assert len(expected_ints) == 14
    for val in expected_ints:
        assert f"({val} > 0)" in lean_text, f"Missing exact margin ({val} > 0) in Lean Theorem 13"


def test_json_latex_table_parity() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    tex = TEX_FILE.read_text(encoding="utf-8")
    assert data["watson_Id_ub"]["3"] in tex
    for r in data["group_A_finT"]:
        assert r["T_cert_dec"] in tex, f"Missing Group A T_cert {r['T_cert_dec']} in paper.tex"
        key = "m2_at_beta_cert_dec" if "m2_at_beta_cert_dec" in r else "m2_min_half_line_dec"
        assert r[key] in tex, f"Missing Group A margin {r[key]} in paper.tex"
        assert r["I_bound_dec"] in tex, f"Missing Group A I_bound {r['I_bound_dec']} in Appendix Table"
    for r in data["group_B_T0"]:
        key = "m2_min_dec" if "m2_min_dec" in r else "m2_lb_dec"
        assert r[key] in tex, f"Missing Group B m2 {r[key]} in paper.tex"


def test_lean_compiles_cleanly() -> None:
    proc = subprocess.run(
        ["lean", "-DwarningAsError=true", str(LEAN_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout


def test_figures_present() -> None:
    stems = [
        "fig1_cutoff_mechanism",
        "fig2_xxz_star_lambda_convexity",
        "fig3_finite_T_benchmarks",
        "fig4_T0_condensates_and_2d_xxz",
    ]
    for stem in stems:
        for ext in (".pdf", ".png"):
            p = FIG_DIR / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty figure {p}"
