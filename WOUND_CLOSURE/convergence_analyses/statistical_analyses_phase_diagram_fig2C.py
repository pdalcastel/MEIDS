#!/usr/bin/env python3
"""
Merged quantitative/qualitative horizon analysis for wound-healing simulations.
This script plots the statistical phase diagram panel.

This script merges the two workflows in:
    1. merged_convergence_analysis.py
    2. plot_failed_wN_vs_L.py

It keeps the same input paths:
    - Files/closure_times.txt
    - Runs/wN=<wN>_L=<L>_BC=<True|False>_<replicate>/simulation_results.txt

Main outputs:
    - required_domain_size_summary.csv
    - largest_nonclosing_summary.csv
    - qualitative_horizon_for_phase_diagram.csv
    - phase_diagram_interpolated_horizons.csv
    - phase_diagram_regimes.pdf
    - phase_diagram_regimes.png

The phase diagram uses three regions:
    - non-closing regime
    - closing but boundary-condition-sensitive closure-time regime
    - closing and boundary-condition-insensitive closure-time regime

By default, the quantitative horizon used for the phase diagram is L_star_BC,
because that line answers: when does closure time stop depending on BC?  If you
want the stricter MEIDS-like line, set PHASE_QUANT_COLUMN = "L_star_final".
"""

from __future__ import annotations
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

try:
    from scipy.interpolate import PchipInterpolator, interp1d
except Exception:  # pragma: no cover - SciPy is already required by t-test code.
    PchipInterpolator = None
    interp1d = None


# -----------------------------
# Configuration
# -----------------------------

HALF_WINDOW = 2

ACCEPTANCE_TH = 0.05
DELTA_BC = 0.05      # relative equivalence margin for the BC test
DELTA_SAT = 0.1      # relative-slope equivalence margin for the saturation test

# True corresponds to the fluid-like BC and False to the solid-like BC in the
# simulation folder names and parameter table.
FLUID_BC_VALUE = True
SOLID_BC_VALUE = False

# Use L_star_BC for the requested "closure time is BC-insensitive" horizon.
# Change to "L_star_final" to require both BC-insensitivity and saturation.
PHASE_QUANT_COLUMN = "L_star_final"

# How to combine BC-specific non-closing lines into one qualitative horizon.
#   "any_bc_fails" : default/conservative. Below this line, at least one BC
#                    has a consistently non-closing point.
#   "solid_only"   : use only the solid-boundary non-closing line.
#   "fluid_only"   : use only the fluid-boundary non-closing line.
#   "all_bcs_fail" : below this line, every available BC has a non-closing point.
QUALITATIVE_HORIZON_MODE = "any_bc_fails"

# Treat final wound area as closed if it is numerically this close to zero.
CLOSURE_ATOL = 1e-9

# Interpolation settings for the phase diagram.
N_PHASE_GRID = 600
EXTEND_HORIZON_ENDPOINTS = True

BASE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = BASE_DIR
INPUT_FILE = BASE_DIR / "Files" / "closure_times.txt"
RUNS_ROOT = SCRIPT_DIR / "FailedHealing" / "Runs"
OUTPUT_DIR = BASE_DIR


# -----------------------------
# General helpers
# -----------------------------


def set_plot_style() -> None:
    mpl.rcParams.update(
        {
            "figure.figsize": (7.0, 4.8),
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.4,
            "lines.markersize": 5.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
        }
    )


def output_path(filename: str) -> Path:
    return OUTPUT_DIR / filename


def as_float_array(values: Iterable[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def finite_values(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if np.isfinite(v)]


def finite_nanmax(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return max(vals) if vals else np.nan


def bc_to_bool(value) -> bool:
    """Normalize BC values from booleans, strings, or numeric flags."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        raise ValueError("BC value is missing")

    text = str(value).strip().lower()

    if text in {"true", "t", "1", "fluid", "fluid bc", "fluid-like", "compliant"}:
        return True

    if text in {"false", "f", "0", "solid", "solid bc", "solid-like", "rigid"}:
        return False

    raise ValueError(f"Could not parse BC value: {value!r}")


def bc_label(bc: bool) -> str:
    return "Fluid BC" if bool(bc) else "Solid BC"


def bc_short_label(bc: bool) -> str:
    return "Fluid" if bool(bc) else "Solid"


def require_columns(df: pd.DataFrame, columns: Sequence[str], source: Path) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


# -----------------------------
# Statistical helpers
# -----------------------------


def tost_pvalue(d: float, se: float, delta: float, df: float) -> float:
    """
    Two one-sided tests (TOST) p-value for equivalence.

    The test asks whether d lies inside (-delta, +delta). A small returned
    p-value supports practical equivalence under the chosen margin.
    """
    vals = np.asarray([d, se, delta, df], dtype=float)

    if not np.all(np.isfinite(vals)) or se <= 0 or delta <= 0 or df <= 0:
        return np.nan

    t1 = (d + delta) / se
    t2 = (d - delta) / se

    p1 = 1.0 - t.cdf(t1, df)
    p2 = t.cdf(t2, df)

    return float(np.maximum(p1, p2))


def first_persistently_below(
    L_values: Sequence[float],
    p_values: Sequence[float],
    threshold: float = ACCEPTANCE_TH,
) -> float:
    """
    First L for which all following finite p-values remain below threshold.

    Non-finite p-values are ignored in the persistence check, but the starting
    point itself must be finite and below threshold.
    """
    L_arr = np.asarray(L_values, dtype=float)
    p_arr = np.asarray(p_values, dtype=float)

    if L_arr.size == 0 or p_arr.size == 0:
        return np.nan

    finite = np.isfinite(p_arr)
    below = finite & (p_arr < threshold)

    for i in range(len(p_arr)):
        if not below[i]:
            continue

        tail_finite = finite[i:]
        if not np.any(tail_finite):
            continue

        if np.all(below[i:][tail_finite]):
            return float(L_arr[i])

    return np.nan


# Backward-compatible alias matching the original script's name.
def first_persistently_significant_L(
    L_values: Sequence[float],
    p_values: Sequence[float],
    threshold: float = ACCEPTANCE_TH,
) -> float:
    return first_persistently_below(L_values, p_values, threshold)


# -----------------------------
# Quantitative horizon analysis
# -----------------------------


def load_closure_time_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        warnings.warn(f"Could not find closure-time input file: {INPUT_FILE}")
        return pd.DataFrame()

    df = pd.read_csv(INPUT_FILE)
    require_columns(df, ["wN", "L", "BC", "closure_time"], INPUT_FILE)

    df = df.copy()
    df["wN"] = pd.to_numeric(df["wN"], errors="coerce")
    df["L"] = pd.to_numeric(df["L"], errors="coerce")
    df["closure_time"] = pd.to_numeric(df["closure_time"], errors="coerce")
    df["BC_bool"] = df["BC"].map(bc_to_bool)

    df = df.dropna(subset=["wN", "L", "closure_time", "BC_bool"])
    df["wN"] = df["wN"].astype(int)

    return df


def local_linear_fit_values(
    df_wN: pd.DataFrame,
    L_values: np.ndarray,
    fit_L_values: np.ndarray,
) -> dict[tuple[bool, float], dict[str, float]]:
    central_values: dict[tuple[bool, float], dict[str, float]] = {}

    for bc in sorted(df_wN["BC_bool"].unique()):
        df_bc = df_wN[df_wN["BC_bool"] == bc]

        for L0 in fit_L_values:
            idx_candidates = np.where(L_values == L0)[0]
            if len(idx_candidates) == 0:
                continue

            idx = int(idx_candidates[0])
            start = max(0, idx - HALF_WINDOW)
            stop = min(len(L_values), idx + HALF_WINDOW + 1)
            L_window = L_values[start:stop]

            df_combined = df_bc[df_bc["L"].isin(L_window)]

            x = df_combined["L"].to_numpy(dtype=float) - float(L0)
            y = df_combined["closure_time"].to_numpy(dtype=float)
            n = len(y)

            if n < 3 or len(np.unique(x)) < 2:
                continue

            try:
                popt, pcov = np.polyfit(x, y, deg=1, cov=True)
            except Exception as exc:
                warnings.warn(
                    f"Skipping local fit for wN={df_wN['wN'].iloc[0]}, "
                    f"BC={bc_label(bc)}, L={L0}: {exc}"
                )
                continue

            m = float(popt[0])
            c = float(popt[1])
            fit_df = float(n - 2)

            var_m = float(pcov[0, 0])
            var_c = float(pcov[1, 1])
            cov_mc = float(pcov[0, 1])

            if not np.isfinite(c) or np.isclose(c, 0.0):
                r = np.nan
                var_r = np.nan
            else:
                r = (m * float(L0)) / c
                var_r = (
                    (float(L0) / c) ** 2 * var_m
                    + ((m * float(L0)) / (c**2)) ** 2 * var_c
                    - 2.0 * (float(L0) / c) * ((m * float(L0)) / (c**2)) * cov_mc
                )
                var_r = max(float(var_r), 0.0) if np.isfinite(var_r) else np.nan

            var_c = max(var_c, 0.0) if np.isfinite(var_c) else np.nan

            central_values[(bool(bc), float(L0))] = {
                "closure": c,
                "closure_error": float(np.sqrt(var_c)) if np.isfinite(var_c) else np.nan,
                "fit_df": fit_df,
                "relative_slope": float(r) if np.isfinite(r) else np.nan,
                "relative_slope_error": float(np.sqrt(var_r)) if np.isfinite(var_r) else np.nan,
            }

    return central_values


def plot_bc_difference_panel(
    wN: int,
    fit_L_values: np.ndarray,
    bc_p_values: np.ndarray,
    L_star_BC: float,
) -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.45))

    ax.plot(fit_L_values, bc_p_values, marker="o", markerfacecolor="white")
    ax.axhline(ACCEPTANCE_TH, linestyle="--", color="gray", label=fr"$p<{ACCEPTANCE_TH}$")

    if np.isfinite(L_star_BC):
        ax.axvline(L_star_BC, linestyle="-.", color="gray", label=fr"$L^*={L_star_BC:.0f}$")

    ax.set_xlabel(r"$L$")
    ax.set_ylabel("TOST p-value")
    ax.legend(title=fr"$w_N={wN}$")
    fig.tight_layout()
    fig.savefig(output_path(f"panel_bc_difference_wN_{wN}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_saturation_panel(
    wN: int,
    fit_L_values: np.ndarray,
    p_sat_by_bc: dict[bool, np.ndarray],
    L_star_sat: float,
) -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.45))

    for bc in [SOLID_BC_VALUE, FLUID_BC_VALUE]:
        if bc not in p_sat_by_bc:
            continue
        ax.plot(
            fit_L_values,
            p_sat_by_bc[bc],
            marker="o",
            markerfacecolor="white",
            label=bc_label(bc),
        )

    ax.axhline(ACCEPTANCE_TH, linestyle="--", color="gray")

    if np.isfinite(L_star_sat):
        ax.axvline(L_star_sat, linestyle="-.", color="gray", label=fr"$L^*={L_star_sat:.0f}$")

    ax.set_xlabel(r"$L$")
    ax.set_ylabel("TOST p-value")
    ax.legend(title=fr"$w_N={wN}$")
    fig.tight_layout()
    fig.savefig(output_path(f"panel_saturation_test_wN_{wN}.pdf"), bbox_inches="tight")
    plt.close(fig)


def analyze_convergence() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the BC-difference and saturation analysis from closure_times.txt."""
    df = load_closure_time_data()

    if df.empty:
        return pd.DataFrame(), df

    summary_results: list[dict[str, object]] = []
    pointwise_results: list[dict[str, object]] = []

    for wN in np.sort(df["wN"].unique()):
        df_wN = df[df["wN"] == wN]
        L_values = np.sort(df_wN["L"].unique().astype(float))

        if len(L_values) < 2 * HALF_WINDOW + 1:
            warnings.warn(
                f"Skipping wN={wN}: need at least {2 * HALF_WINDOW + 1} L values "
                f"for HALF_WINDOW={HALF_WINDOW}."
            )
            continue

        fit_L_values = L_values[HALF_WINDOW:-HALF_WINDOW]
        central_values = local_linear_fit_values(df_wN, L_values, fit_L_values)

        bc_values = sorted(df_wN["BC_bool"].unique())
        if not ({SOLID_BC_VALUE, FLUID_BC_VALUE}.issubset(set(bc_values))):
            warnings.warn(f"Skipping BC-difference test for wN={wN}: both BCs are not present.")
            continue

        bc_a = SOLID_BC_VALUE
        bc_b = FLUID_BC_VALUE

        bc_p_values: list[float] = []

        for L0 in fit_L_values:
            A = central_values.get((bc_a, float(L0)))
            B = central_values.get((bc_b, float(L0)))

            if A is None or B is None:
                p = np.nan
                diff = np.nan
                delta_rel = np.nan
            else:
                diff = A["closure"] - B["closure"]
                sem_diff = np.sqrt(A["closure_error"] ** 2 + B["closure_error"] ** 2)

                numerator = (A["closure_error"] ** 2 + B["closure_error"] ** 2) ** 2
                denominator = (
                    A["closure_error"] ** 4 / A["fit_df"]
                    + B["closure_error"] ** 4 / B["fit_df"]
                )
                diff_df = numerator / denominator if denominator > 0 else np.nan

                delta_rel = DELTA_BC * (A["closure"] + B["closure"]) / 2.0
                p = tost_pvalue(diff, sem_diff, delta_rel, diff_df)

            bc_p_values.append(p)
            pointwise_results.append(
                {
                    "wN": int(wN),
                    "L": float(L0),
                    "test": "BC_difference",
                    "BC": "Solid_minus_Fluid",
                    "p_value": p,
                    "difference": diff,
                    "delta_rel": delta_rel,
                }
            )

        bc_p_values_arr = np.asarray(bc_p_values, dtype=float)
        L_star_BC = first_persistently_below(fit_L_values, bc_p_values_arr, ACCEPTANCE_TH)

        plot_bc_difference_panel(int(wN), fit_L_values, bc_p_values_arr, L_star_BC)

        p_sat_by_bc: dict[bool, np.ndarray] = {}
        saturation_thresholds: list[float] = []

        for bc in [SOLID_BC_VALUE, FLUID_BC_VALUE]:
            p_sat: list[float] = []

            for L0 in fit_L_values:
                result = central_values.get((bc, float(L0)))

                if result is None:
                    p = np.nan
                else:
                    p = tost_pvalue(
                        result["relative_slope"],
                        result["relative_slope_error"],
                        DELTA_SAT,
                        result["fit_df"],
                    )

                p_sat.append(p)
                pointwise_results.append(
                    {
                        "wN": int(wN),
                        "L": float(L0),
                        "test": "saturation",
                        "BC": bc_label(bc),
                        "p_value": p,
                        "difference": np.nan,
                        "delta_rel": DELTA_SAT,
                    }
                )

            p_sat_arr = np.asarray(p_sat, dtype=float)
            p_sat_by_bc[bc] = p_sat_arr

            local_threshold = first_persistently_below(fit_L_values, p_sat_arr, ACCEPTANCE_TH)
            saturation_thresholds.append(local_threshold)

        L_star_sat = finite_nanmax(saturation_thresholds)
        L_star_final = finite_nanmax([L_star_BC, L_star_sat])

        if np.isfinite(L_star_sat) and np.isfinite(L_star_BC):
            criterion = "SAT" if L_star_sat >= L_star_BC else "BC"
        elif np.isfinite(L_star_sat):
            criterion = "SAT"
        elif np.isfinite(L_star_BC):
            criterion = "BC"
        else:
            criterion = "none"

        plot_saturation_panel(int(wN), fit_L_values, p_sat_by_bc, L_star_sat)

        summary_results.append(
            {
                "wN": int(wN),
                "L_star_BC": L_star_BC,
                "L_star_sat": L_star_sat,
                "L_star_final": L_star_final,
                "criterion": criterion,
            }
        )

    summary_df = pd.DataFrame(summary_results)
    pointwise_df = pd.DataFrame(pointwise_results)

    if not summary_df.empty:
        summary_df.to_csv(output_path("required_domain_size_summary.csv"), index=False)
        plot_required_domain_sizes(summary_df)

    if not pointwise_df.empty:
        pointwise_df.to_csv(output_path("quantitative_horizon_pointwise_tests.csv"), index=False)

    return summary_df, df


def plot_required_domain_sizes(summary_df: pd.DataFrame) -> None:
    # Plot 1: BC horizon
    fig, ax = plt.subplots(figsize=(3.2, 2.55))
    ax.plot(summary_df["wN"], summary_df["L_star_BC"], "o")
    ax.set_xlabel(r"$w_N$")
    ax.set_ylabel(r"$L^*_{BC}$")
    fig.tight_layout()
    fig.savefig(output_path("required_domain_size_BC.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Plot 2: saturation horizon
    fig, ax = plt.subplots(figsize=(3.2, 2.55))
    ax.plot(summary_df["wN"], summary_df["L_star_sat"], "o")
    ax.set_xlabel(r"$w_N$")
    ax.set_ylabel(r"$L^*_{sat}$")
    fig.tight_layout()
    fig.savefig(output_path("required_domain_size_saturation.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Plot 3: final/conservative horizon
    fig, ax = plt.subplots(figsize=(3.2, 2.55))
    for _, row in summary_df.iterrows():
        marker = "o" if row["criterion"] == "SAT" else "s"
        ax.plot(row["wN"], row["L_star_final"], marker=marker, linestyle="None")
    ax.set_xlabel(r"$w_N$")
    ax.set_ylabel(r"$L^*$")
    fig.tight_layout()
    fig.savefig(output_path("required_domain_size_final.pdf"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Qualitative/non-closing horizon analysis
# -----------------------------


def parse_parameters(folder_name: str) -> Optional[tuple[bool, float, int, int]]:
    """
    Parse folders of the form:
        wN=545_L=18_BC=False_2
    """
    match = re.match(
        r"wN=(\d+)_L=([0-9]*\.?[0-9]+)_BC=(True|False)_(\d+)$",
        folder_name,
    )

    if match is None:
        return None

    wN, L, BC, replicate = match.groups()
    return bc_to_bool(BC), float(L), int(wN), int(replicate)


def final_wound_area(filepath: Path) -> float:
    """Return the wound area at the final parseable recorded MCS."""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in reversed(lines):
        pieces = [piece.strip() for piece in line.split(",")]
        if len(pieces) < 2:
            continue

        try:
            return float(pieces[1])
        except ValueError:
            continue

    raise ValueError(f"No parseable wound-area line found in {filepath}")


def analyze_closure_status() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read Runs/ and identify all_closed, all_open, and mixed parameter sets."""
    if not RUNS_ROOT.exists():
        warnings.warn(f"Could not find runs directory: {RUNS_ROOT}")
        return pd.DataFrame(), pd.DataFrame()

    results: dict[tuple[bool, float, int], list[dict[str, object]]] = defaultdict(list)

    for param_dir in sorted(RUNS_ROOT.iterdir()):
        if not param_dir.is_dir():
            continue

        parsed = parse_parameters(param_dir.name)
        if parsed is None:
            print(f"Skipping unrecognised folder: {param_dir.name}")
            continue

        bc, L, wN, replicate = parsed
        result_file = param_dir / "simulation_results.txt"

        if not result_file.exists():
            print(f"Missing file: {result_file}")
            continue

        try:
            final_area = final_wound_area(result_file)
        except Exception as exc:
            warnings.warn(f"Skipping {result_file}: {exc}")
            continue

        closed = bool(np.isclose(final_area, 0.0, atol=CLOSURE_ATOL))

        results[(bc, float(L), int(wN))].append(
            {
                "replicate": int(replicate),
                "folder": param_dir.name,
                "closed": closed,
                "final_wound_area": final_area,
            }
        )

    print("\nChecking replicate consistency...\n")

    parameter_status: list[dict[str, object]] = []

    for (bc, L, wN), reps in sorted(results.items(), key=lambda item: (item[0][2], item[0][1], item[0][0])):
        statuses = [bool(r["closed"]) for r in reps]
        n_closed = int(sum(statuses))
        n_replicates = int(len(statuses))

        if all(statuses):
            status = "all_closed"
        elif not any(statuses):
            status = "all_open"
        else:
            status = "mixed"
            print("=" * 80)
            print("WARNING: Parameter set is not deterministic\n")
            print(f"BC = {bc_label(bc)}")
            print(f"L  = {L}")
            print(f"wN = {wN}\n")

            for r in sorted(reps, key=lambda x: x["replicate"]):
                state = "HEALED" if r["closed"] else "NOT HEALED"
                print(f"Replicate {int(r['replicate']):2d}: {state:11s}   ({r['folder']})")

            print()

        parameter_status.append(
            {
                "BC_bool": bool(bc),
                "BC_label": bc_label(bc),
                "L": float(L),
                "wN": int(wN),
                "n_replicates": n_replicates,
                "n_closed": n_closed,
                "n_open": n_replicates - n_closed,
                "fraction_closed": n_closed / n_replicates if n_replicates else np.nan,
                "status": status,
            }
        )

    status_df = pd.DataFrame(parameter_status)

    if status_df.empty:
        warnings.warn("No simulation status records were found in Runs/.")
        return status_df, pd.DataFrame()

    status_df.to_csv(output_path("closure_status_summary.csv"), index=False)

    largest_records: list[dict[str, object]] = []

    for bc in [SOLID_BC_VALUE, FLUID_BC_VALUE]:
        df_bc = status_df[status_df["BC_bool"] == bc]
        for wN in sorted(df_bc["wN"].unique()):
            candidates = df_bc[df_bc["wN"] == wN].sort_values("L", ascending=False)
            selected = candidates[candidates["status"] == "all_open"]

            if selected.empty:
                continue

            row = selected.iloc[0]
            largest_records.append(
                {
                    "BC_bool": bool(bc),
                    "BC_label": bc_label(bc),
                    "wN": int(wN),
                    "L_largest_nonclosing": float(row["L"]),
                }
            )

    largest_df = pd.DataFrame(largest_records)

    print("\n=========================================================")
    print("Largest domain size for which ALL replicates fail to heal")
    print("=========================================================\n")

    if largest_df.empty:
        print("No consistently non-healing parameter sets were found.\n")
    else:
        for _, row in largest_df.sort_values(["BC_bool", "wN"]).iterrows():
            print(
                f"{bc_short_label(bool(row['BC_bool'])):5s}   "
                f"wN = {int(row['wN']):5d}   "
                f"Largest consistently non-healing L = {float(row['L_largest_nonclosing'])}"
            )
        print()

        largest_df.to_csv(output_path("largest_nonclosing_summary.csv"), index=False)
        plot_largest_nonclosing(largest_df)

    return status_df, largest_df


def plot_largest_nonclosing(largest_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots()

    colors = {FLUID_BC_VALUE: "#0072B2", SOLID_BC_VALUE: "#D55E00"}
    markers = {FLUID_BC_VALUE: "o", SOLID_BC_VALUE: "s"}
    linestyles = {FLUID_BC_VALUE: "-", SOLID_BC_VALUE: "--"}

    for bc in [SOLID_BC_VALUE, FLUID_BC_VALUE]:
        data = largest_df[largest_df["BC_bool"] == bc].sort_values("wN")
        if data.empty:
            continue

        ax.plot(
            data["wN"],
            data["L_largest_nonclosing"],
            color=colors[bc],
            marker=markers[bc],
            linestyle=linestyles[bc],
            linewidth=2,
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label=bc_label(bc),
        )

    ax.set_xlabel(r"$w_N$")
    ax.set_ylabel(r"Largest non-healing domain size $L$")
    ax.set_title("Largest domain size that does not reliably heal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path("largest_nonclosing_domain_size.pdf"), bbox_inches="tight")
    plt.close(fig)


def build_qualitative_horizon(largest_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse BC-specific non-closing points into one phase-diagram line."""
    if largest_df.empty:
        return pd.DataFrame(columns=["wN", "L_qualitative_horizon", "mode"])

    mode = QUALITATIVE_HORIZON_MODE.lower().strip()

    if mode == "any_bc_fails":
        out = (
            largest_df.groupby("wN", as_index=False)["L_largest_nonclosing"]
            .max()
            .rename(columns={"L_largest_nonclosing": "L_qualitative_horizon"})
        )
    elif mode == "all_bcs_fail":
        out = (
            largest_df.groupby("wN", as_index=False)["L_largest_nonclosing"]
            .min()
            .rename(columns={"L_largest_nonclosing": "L_qualitative_horizon"})
        )
    elif mode == "solid_only":
        out = largest_df[largest_df["BC_bool"] == SOLID_BC_VALUE][
            ["wN", "L_largest_nonclosing"]
        ].rename(columns={"L_largest_nonclosing": "L_qualitative_horizon"})
    elif mode == "fluid_only":
        out = largest_df[largest_df["BC_bool"] == FLUID_BC_VALUE][
            ["wN", "L_largest_nonclosing"]
        ].rename(columns={"L_largest_nonclosing": "L_qualitative_horizon"})
    else:
        raise ValueError(
            "QUALITATIVE_HORIZON_MODE must be one of: "
            "any_bc_fails, all_bcs_fail, solid_only, fluid_only"
        )

    out = out.sort_values("wN").reset_index(drop=True)
    out["mode"] = mode

    if not out.empty:
        out.to_csv(output_path("qualitative_horizon_for_phase_diagram.csv"), index=False)

    return out


# -----------------------------
# Phase diagram helpers
# -----------------------------


def horizon_points(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    y_out_col: str,
) -> pd.DataFrame:
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return pd.DataFrame(columns=[x_col, y_out_col])

    out = df[[x_col, y_col]].copy()
    out[x_col] = pd.to_numeric(out[x_col], errors="coerce")
    out[y_col] = pd.to_numeric(out[y_col], errors="coerce")
    out = out.dropna(subset=[x_col, y_col])

    if out.empty:
        return pd.DataFrame(columns=[x_col, y_out_col])

    out = out.groupby(x_col, as_index=False)[y_col].mean()
    out = out.rename(columns={y_col: y_out_col}).sort_values(x_col).reset_index(drop=True)
    return out


def interpolate_horizon(
    points: pd.DataFrame,
    x_eval: np.ndarray,
    y_col: str,
    label: str,
) -> np.ndarray:
    if points.empty:
        warnings.warn(f"No points found for {label}; the corresponding phase boundary cannot be drawn.")
        return np.full_like(x_eval, np.nan, dtype=float)

    x = points["wN"].to_numpy(dtype=float)
    y = points[y_col].to_numpy(dtype=float)

    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]

    if len(x) == 0:
        warnings.warn(f"No finite points found for {label}; the corresponding phase boundary cannot be drawn.")
        return np.full_like(x_eval, np.nan, dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if len(x) == 1:
        return np.full_like(x_eval, y[0], dtype=float)

    if PchipInterpolator is not None and len(x) >= 3:
        interpolator = PchipInterpolator(x, y, extrapolate=False)
        y_eval = np.asarray(interpolator(x_eval), dtype=float)
    elif interp1d is not None:
        interpolator = interp1d(x, y, kind="linear", bounds_error=False, fill_value=np.nan)
        y_eval = np.asarray(interpolator(x_eval), dtype=float)
    else:
        y_eval = np.interp(x_eval, x, y, left=np.nan, right=np.nan)

    outside_left = x_eval < x[0]
    outside_right = x_eval > x[-1]

    if np.any(outside_left) or np.any(outside_right):
        msg = (
            f"{label} points span wN={x[0]} to {x[-1]}, but the axis spans "
            f"wN={x_eval[0]} to {x_eval[-1]}."
        )
        if EXTEND_HORIZON_ENDPOINTS:
            warnings.warn(msg + " Extending the endpoint values for plotting.")
            y_eval[outside_left] = y[0]
            y_eval[outside_right] = y[-1]
        else:
            warnings.warn(msg + " Leaving the outside region unpainted.")

    return y_eval


def get_axis_limits(
    closure_df: pd.DataFrame,
    status_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    qualitative_horizon_df: pd.DataFrame,
) -> tuple[float, float, float, float]:
    wN_values: list[float] = []
    L_values: list[float] = []

    if not closure_df.empty:
        wN_values.extend(finite_values(closure_df["wN"]))
        L_values.extend(finite_values(closure_df["L"]))

    if not status_df.empty:
        wN_values.extend(finite_values(status_df["wN"]))
        L_values.extend(finite_values(status_df["L"]))

    if not summary_df.empty:
        wN_values.extend(finite_values(summary_df["wN"]))
        for col in ["L_star_BC", "L_star_sat", "L_star_final"]:
            if col in summary_df.columns:
                L_values.extend(finite_values(summary_df[col]))

    if not qualitative_horizon_df.empty:
        wN_values.extend(finite_values(qualitative_horizon_df["wN"]))
        L_values.extend(finite_values(qualitative_horizon_df["L_qualitative_horizon"]))

    if not wN_values or not L_values:
        raise ValueError("Cannot determine axis limits because no finite wN/L values were found.")

    wN_min = min(wN_values)
    wN_max = max(wN_values)
    L_min = min(L_values)
    L_max = max(L_values)

    if np.isclose(wN_min, wN_max):
        wN_min -= 1.0
        wN_max += 1.0

    if np.isclose(L_min, L_max):
        L_min -= 1.0
        L_max += 1.0

    return float(wN_min), float(wN_max), float(L_min), float(L_max)


def contiguous_true_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, stop) index segments where mask is True."""
    if len(mask) == 0:
        return []

    starts: list[int] = []
    stops: list[int] = []

    in_segment = False
    start = 0

    for i, val in enumerate(mask):
        if val and not in_segment:
            start = i
            in_segment = True
        elif not val and in_segment:
            starts.append(start)
            stops.append(i)
            in_segment = False

    if in_segment:
        starts.append(start)
        stops.append(len(mask))

    return list(zip(starts, stops))





def make_phase_diagram(
    summary_df: pd.DataFrame,
    closure_df: pd.DataFrame,
    status_df: pd.DataFrame,
    largest_df: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    if summary_df.empty:
        warnings.warn("Skipping phase diagram because quantitative horizon data are missing.")
        return None

    if PHASE_QUANT_COLUMN not in summary_df.columns:
        raise ValueError(f"PHASE_QUANT_COLUMN={PHASE_QUANT_COLUMN!r} is not in required_domain_size_summary.")

    qualitative_horizon_df = build_qualitative_horizon(largest_df)
    if qualitative_horizon_df.empty:
        warnings.warn("Skipping phase diagram because qualitative/non-closing horizon data are missing.")
        return None

    quant_points = horizon_points(summary_df, "wN", PHASE_QUANT_COLUMN, "L_quantitative_horizon")
    qual_points = horizon_points(
        qualitative_horizon_df,
        "wN",
        "L_qualitative_horizon",
        "L_qualitative_horizon",
    )

    if quant_points.empty or qual_points.empty:
        warnings.warn("Skipping phase diagram because at least one horizon has no finite points.")
        return None

    wN_min, wN_max, L_min, L_max = get_axis_limits(
        closure_df,
        status_df,
        summary_df,
        qualitative_horizon_df,
    )

    x_grid = np.linspace(wN_min, wN_max, N_PHASE_GRID)
    quant_y = interpolate_horizon(quant_points, x_grid, "L_quantitative_horizon", "quantitative horizon")
    qual_y = interpolate_horizon(qual_points, x_grid, "L_qualitative_horizon", "qualitative horizon")

    quant_y = np.clip(quant_y, L_min, L_max)
    qual_y = np.clip(qual_y, L_min, L_max)

    # Do not let the BC-insensitive-and-closing region begin below the
    # non-closing horizon if noisy/interpolated curves cross.
    top_of_sensitive_region = np.maximum(quant_y, qual_y)

    bottom = np.full_like(x_grid, L_min, dtype=float)
    top = np.full_like(x_grid, L_max, dtype=float)

    interpolation_df = pd.DataFrame(
        {
            "wN": x_grid,
            "L_qualitative_horizon": qual_y,
            "L_quantitative_horizon": quant_y,
            "L_closing_BC_insensitive_boundary": top_of_sensitive_region,
        }
    )
    interpolation_df.to_csv(output_path("phase_diagram_interpolated_horizons.csv"), index=False)

    combined_points = pd.concat(
        [
            quant_points.assign(horizon="quantitative", mode=PHASE_QUANT_COLUMN).rename(
                columns={"L_quantitative_horizon": "L"}
            ),
            qual_points.assign(horizon="qualitative", mode=QUALITATIVE_HORIZON_MODE).rename(
                columns={"L_qualitative_horizon": "L"}
            ),
        ],
        ignore_index=True,
    )
    combined_points.to_csv(output_path("phase_diagram_horizon_points.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.set_box_aspect(1)   # square plotting region


    blue = "#e7e419"   # yellow
    green  = "#92BCE4" # "#3B528B"   # blue
    red   = "#e0e0e0"   # grey

    gray = "#7F7F7F"  # gray
    dark_blue = "#43558C"  # dark blue

    # maybe these are better
    #yellow = "#FDE725"
    #blue   = "#43558C"
    #grey   = "#7F7F7F"

    #green = "#009E73"
    #blue = "#0072B2"
    #red = "#D55E00"
    #gray = "0.20"

    x_span = wN_max - wN_min
    L_span = L_max - L_min
    slope = -0.18 * L_span / x_span if x_span > 0 else -0.18
    stripe_spacing = 0.005 * L_span if L_span > 0 else 1.0

# ------------------------------------------------------------------
# Shaded regions
# ------------------------------------------------------------------

    ax.fill_between(
        x_grid,
        top_of_sensitive_region,
        top,
        color=green,
        alpha=0.60,
        zorder=1,
    )

    ax.fill_between(
        x_grid,
        qual_y,
        top_of_sensitive_region,
        color=blue,
        alpha=0.30,
        zorder=1,
    )

    ax.fill_between(
        x_grid,
        bottom,
        qual_y,
        color=red,
        alpha=0.50,
        zorder=1,
    )

    # ------------------------------------------------------------------
    # Region labels
    # ------------------------------------------------------------------
    '''
    ax.text(
        900, 85,
        "A",
        ha="center",
        va="center",
        fontsize=26,
        fontweight=600,
        color="0.15",
        #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    )

    ax.text(
        1200, 58,
        "B",
        ha="center",
        va="center",
        fontsize=26,
        fontweight=600,
        color="0.15",
        #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    )

    ax.text(
        1600, 38,
        "C",
        ha="center",
        va="center",
        fontsize=26,
        fontweight=600,
        color="0.15",
        #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    )
    '''

    # handles = [
    #     Patch(facecolor=green, alpha=0.30,
    #         label="BC-insensitive closure"),
    #     Patch(facecolor=blue, alpha=0.30,
    #         label="BC-sensitive closure"),
    #     Patch(facecolor=red, alpha=0.30,
    #         label="No closure"),
    # ]

    # Horizon lines and their source points.
    ax.plot(
        x_grid,
        quant_y,
        color=dark_blue,
        linestyle="-",
        linewidth=3.5,
        zorder=3,
    )
    ax.plot(
        x_grid,
        qual_y,
        color=gray,
        linestyle="-",
        linewidth=3.5,
        zorder=3,
    )
    '''
    ax.text(
    1400,
    np.interp(1400, x_grid, quant_y)+1.0,
    "MEIDS",
    rotation=29,
    rotation_mode="anchor",
    color="darkgreen",
    fontsize=26,
    #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    ha="left",
    va="bottom",
    )

    ax.text(
        1500,
        np.interp(1500, x_grid, qual_y) - 2.5,
        "$L_{qual}$",
        rotation=15,
        rotation_mode="anchor",
        color="brown",
        fontsize=26,
        #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
        ha="left",
        va="top",
    )
    '''


    ax.scatter(
        quant_points["wN"],
        quant_points["L_quantitative_horizon"],
        s=34,
        facecolor="white",
        edgecolor=dark_blue,
        linewidth=1.2,
        zorder=4,
    )
    ax.scatter(
        qual_points["wN"],
        qual_points["L_qualitative_horizon"],
        s=34,
        marker="s",
        facecolor="white",
        edgecolor=gray,
        linewidth=1.2,
        zorder=4,
    )

    # handles.extend(
    #     [
    #         Line2D([0], [0], color=green, linestyle="-", lw=2.0, marker="o", markerfacecolor="white", label="Quantitative horizon"),
    #         Line2D([0], [0], color=red, linestyle="-", lw=2.0, marker="s", markerfacecolor="white", label="Qualitative horizon"),
    #     ]
    # )

    ax.set_xlim(wN_min, 1800)
    ax.set_ylim(30, 100)
    ax.set_xlabel(r"Initial wound size $w_N$",fontsize=20)
    ax.set_ylabel(r"Domain size $L$",fontsize=20)
    ax.tick_params(axis='both', labelsize=16)

    #ax.set_title("Wound-closure regime map")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # ax.legend(
    #     handles=handles,
    #     loc="upper left",
    #     bbox_to_anchor=(1.02, 1.0),
    #     frameon=False,
    #     fontsize=10,
    #     handlelength=1.0,
    #     handleheight=0.7,
    #     handletextpad=0.5,
    #     labelspacing=0.4,
    #     borderaxespad=0.3,
    # )

    fig.tight_layout(rect=[0, 0, 0.78, 1])
    fig.savefig(output_path("phase_diagram_regimes.pdf"), bbox_inches="tight")
    fig.savefig(output_path("phase_diagram_regimes.png"), bbox_inches="tight")
    plt.close(fig)

    return interpolation_df


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    set_plot_style()

    summary_df, closure_df = analyze_convergence()
    status_df, largest_df = analyze_closure_status()

    interpolation_df = make_phase_diagram(summary_df, closure_df, status_df, largest_df)

    print("\n================")
    print("Output summary")
    print("================\n")

    if not summary_df.empty:
        print("Quantitative horizon summary:")
        print(summary_df)
        print()

    if not largest_df.empty:
        print("Largest non-closing summary:")
        print(largest_df)
        print()

    if interpolation_df is not None:
        print(f"Saved phase diagram: {output_path('phase_diagram_regimes.pdf')}")
        print(f"Saved phase diagram PNG: {output_path('phase_diagram_regimes.png')}")
        print(f"Saved interpolated horizons: {output_path('phase_diagram_interpolated_horizons.csv')}")


if __name__ == "__main__":
    main()
