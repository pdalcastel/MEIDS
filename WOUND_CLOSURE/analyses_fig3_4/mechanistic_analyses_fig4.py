# Phase Diagram Plot from the mechanistic MEIDS

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence
from scipy.optimize import brentq
from scipy.special import erfc
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

try:
    from scipy.interpolate import PchipInterpolator, interp1d
except Exception:  # pragma: no cover - SciPy is already required by t-test code.
    PchipInterpolator = None
    interp1d = None


# -----------------------------
# Configuration
# -----------------------------

# True corresponds to the fluid-like BC and False to the solid-like BC in the
# simulation folder names and parameter table.
FLUID_BC_VALUE = True
SOLID_BC_VALUE = False

# Use L_star_BC for the requested "closure time is BC-insensitive" horizon.
# Change to "L_star_final" to require both BC-insensitivity and saturation.
PHASE_QUANT_COLUMN_1 = "L_star"
PHASE_QUANT_COLUMN_2 = "L_qual"


# Treat final wound area as closed if it is numerically this close to zero.
CLOSURE_ATOL = 1e-9
MECH_MEIDS_THRESHOLD = 0.05

# Interpolation settings for the phase diagram.
N_PHASE_GRID = 600
EXTEND_HORIZON_ENDPOINTS = True

BASE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = BASE_DIR
INPUT_FILE = BASE_DIR / "Files" / "closure_times.txt"
#RUNS_ROOT = SCRIPT_DIR / "FailedHealing" / "Runs"
RUNS_ROOT = BASE_DIR / "Files" 
OUTPUT_DIR = BASE_DIR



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
    df["BC"] = df["BC"].map(bc_to_bool)

    #this removes all rows in data where any of the columns wN, L, closure_time, or BC are NaN
    df = df.dropna(subset=["wN", "L", "BC"])
    df["wN"] = df["wN"].astype(int)

    return df


# -----------------------------
# Qualitative/non-closing horizon analysis
# -----------------------------


def parse_parameters(folder_name: str) -> Optional[tuple[bool, float, int, int]]:
    """
    Parse folders of the form:
        wN=545_L=18_BC=False_2 -not anymore
    """
    match = re.match(
        #r"wN=(\d+)_L=([0-9]*\.?[0-9]+)_BC=(True|False)_(\d+)$",
        r"BC=(True|False)_L=([0-9]*\.?[0-9]+)_wN=(\d+)_(\d+)$",
        folder_name,
    )

    if match is None:
        return None

    BC,L,wN,replicate = match.groups()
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

    #print("\nChecking replicate consistency...\n")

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
            #print("=" * 80)
            #print("WARNING: Parameter set is not deterministic\n")
            #print(f"BC = {bc_label(bc)}")
            #print(f"L  = {L}")
            #print(f"wN = {wN}\n")

            for r in sorted(reps, key=lambda x: x["replicate"]):
                state = "HEALED" if r["closed"] else "NOT HEALED"
                #print(f"Replicate {int(r['replicate']):2d}: {state:11s}   ({r['folder']})")

            #print()

        parameter_status.append(
            {
                "BC": bool(bc),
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


    #status_df.to_csv(output_path("closure_status_summary.csv"), index=False)

    largest_records: list[dict[str, object]] = []

    for bc in [SOLID_BC_VALUE, FLUID_BC_VALUE]:
        df_bc = status_df[status_df["BC"] == bc]
        for wN in sorted(df_bc["wN"].unique()):
            candidates = df_bc[df_bc["wN"] == wN].sort_values("L", ascending=False)
            selected = candidates[candidates["status"] == "all_open"]

            if selected.empty:
                continue

            row = selected.iloc[0]
            largest_records.append(
                {
                    "BC": bool(bc),
                    "BC_label": bc_label(bc),
                    "wN": int(wN),
                    "L_largest_nonclosing": float(row["L"]),
                }
            )

    largest_df = pd.DataFrame(largest_records)

    #print("\n=========================================================")
    #print("Largest domain size for which ALL replicates fail to heal")
    #print("=========================================================\n")

    if largest_df.empty:
        #print("No consistently non-healing parameter sets were found.\n")
        pass
    #else:
        #for _, row in largest_df.sort_values(["BC", "wN"]).iterrows():
            #print(
            #    f"{bc_short_label(bool(row['BC'])):5s}   "
            #    f"wN = {int(row['wN']):5d}   "
            #    f"Largest consistently non-healing L = {float(row['L_largest_nonclosing'])}"
            #)
        #print()

        #largest_df.to_csv(output_path("largest_nonclosing_summary.csv"), index=False)
        #plot_largest_nonclosing(largest_df)

    return status_df, largest_df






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
    summary_df: pd.DataFrame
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

    if not summary_df.empty:
        wN_values.extend(finite_values(summary_df["wN"]))
        L_values.extend(finite_values(summary_df["L_star"]))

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





def analyze_convergence() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the BC-difference and saturation analysis from closure_times.txt."""
    
    df = load_closure_time_data()

    if df.empty:
        return pd.DataFrame(), df

    summary_results: list[dict[str, object]] = []
    pointwise_results: list[dict[str, object]] = []

    for wN in np.sort(df["wN"].unique()):
        wound_radius = np.sqrt(wN/np.pi) # initial wound radius for this wN
        df_wN = df[df["wN"] == wN]
        
        # filter bc
        df_wN_bc = df_wN[df_wN["BC"] == SOLID_BC_VALUE].copy()
        if df_wN_bc.empty:
            warnings.warn(f"No BC=False data found for wN={wN}.")
            continue

        D = 0.1  # diffusion coefficient, adjust as needed
        A=0.34
        n_modes = 140
        n_images = 20
        # loop over L
        L_values = np.sort(df_wN_bc["L"].unique().astype(float))


        # # Mean closure time for each domain size, excluding L groups with missing replicates
        # T_by_L = (
        #     df_wN_bc.groupby("L")["closure_time"]
        #     .agg(["mean", "count"])
        #     .reset_index()
        # )

        # # Keep only domain sizes where every replicate has a closure time
        # T_by_L = T_by_L[
        #     T_by_L["count"] == df_wN_bc.groupby("L").size().values
        # ].sort_values("L")

        # # Estimate plateau from the three largest domain sizes
        # T_inf = T_by_L.tail(3)["mean"].mean()

        # # Calculate one reference amplitude for this wN
        # A_ref = wound_radius * np.sqrt(np.pi) / (2 * np.sqrt(D * T_inf))

        # print(
        #     f"wN={wN}, "
        #     f"largest L values={T_by_L.tail(3)['L'].to_list()}, "
        #     f"plateau times={T_by_L.tail(3)['mean'].to_list()}, "
        #     f"T_inf={T_inf:.6g}, "
        #     f"A_ref={A_ref:.6g}, "
        #     f"L_qual={2 * wound_radius * (1 + 1 / A_ref):.6g}"
        # )

        # print(f"wN={wN}: T_inf={T_inf:.3f}, A_ref={A_ref:.4f}")


        for L in L_values:
            
            data_at_L = df_wN_bc[df_wN_bc["L"] == L]

            if data_at_L["closure_time"].isna().any():
                print(
                    f"Skipping wN={wN}, L={L}, BC=False "
                    "because at least one replicate has NaN closure time."
                )
                continue

            closure_time = data_at_L["closure_time"].mean()

            amplitude = wound_radius*np.sqrt(np.pi)/(2*np.sqrt(D*(closure_time)))
        

            T_inf = float(closure_time)
            
            #T_inf = (np.pi*wound_radius**2)/(4*D*A**2)

            def bounded_displacement(t, D, amplitude, L, n_modes, n_images):
                """
                Finite-domain displacement.

                Uses the Fourier representation when L^2/(D t) is small
                and the Jacobi/image representation when L^2/(D t) is large.
                """

                l = L/2 - wound_radius
                #print(t)

                if t <= 0:
                    return 0.0


                dimensionless_time = D * t / l**2

                # ---------------------------------------------------------
                # Fourier representation
                # ---------------------------------------------------------
                if dimensionless_time > 0.5:

                    odd = 2.0 * np.arange(n_modes) + 1.0
                    k = odd * np.pi / (2.0 * l)

                    displacement = (
                        2.0 * amplitude / l
                        * np.sum(
                            (1.0 - np.exp(-D * k**2 * t)) / k**2
                        )
                    )

                    return float(displacement)

                # ---------------------------------------------------------
                # Jacobi/image representation
                # ---------------------------------------------------------
                else:

                    sqrt_Dt = np.sqrt(D * t)

                    displacement = (
                        2.0 * amplitude * sqrt_Dt / np.sqrt(np.pi)
                    )

                    m = np.arange(1, n_images + 1, dtype=float)

                    z = m * l / sqrt_Dt

                    image_terms = (
                        (-1.0) ** m
                        * (
                            2.0 * sqrt_Dt / np.sqrt(np.pi)
                            * np.exp(-z**2)
                            - 2.0 * m * l * erfc(z)
                        )
                    )

                    displacement += (
                        2.0 * amplitude * np.sum(image_terms)
                    )
                    #print(displacement)
                    return float(displacement)

            def root_function(t):
                return bounded_displacement(
                    t,
                    D=D,
                    amplitude=amplitude,
                    L=L,
                    n_modes=n_modes,
                    n_images=n_images
                ) - wound_radius

            a = T_inf / 2
            b = T_inf * 2
            fa = root_function(a)
            fb = root_function(b)

            if fa * fb > 0:
                print(f"No root in [{a}, {b}]: wN={wN}, L={L}, f(a)={fa}, f(b)={fb}")
                continue

            T_bounded = brentq(
                root_function,
                T_inf / 2,
                T_inf * 2
            )


            ratio = abs(T_bounded - T_inf) / T_inf
            #print(wN, L, ratio, T_bounded, T_inf)

            
            #L_qual = 2 * wound_radius * (1 + 1/amplitude)

            pointwise_results.append(
                {
                    "wN": int(wN),
                    "L": L,
                    #"T_qual" : closure_time,
                    #"L_qual": L_qual,
                    #"R0": wound_radius,
                    "Ratio": ratio
                }
            )




        pointwise_df = pd.DataFrame(pointwise_results)
        pointwise_df["MEIDS_BOOL"] = pointwise_df["Ratio"] < MECH_MEIDS_THRESHOLD
        L_star_wN = pointwise_df[(pointwise_df["MEIDS_BOOL"] == True) & (pointwise_df["wN"] == wN)]["L"].min()
        #L_qual = pointwise_df[(pointwise_df["MEIDS_BOOL"] == True) & (pointwise_df["wN"] == wN) & (pointwise_df["L"]==L_star_wN)]["L_qual"]
        #print("L_star ",L_star_wN)
        #print("L_qual ",L_qual)
        #print("wN ",wN)
        #print(L_star_wN)

        # calculating the qualitative horizon L_qual
        # Select the pointwise record corresponding to this wN and L_star
        # qual_row = pointwise_df[
        #     (pointwise_df["wN"] == wN) &
        #     np.isclose(pointwise_df["L"], L_star_wN)
        # ]

        # if qual_row.empty:
        #     warnings.warn(
        #         f"No pointwise closure-time record found at "
        #         f"wN={wN}, L_star={L_star_wN}."
        #     )
        #     T_qual = np.nan
        #     amplitude_qual = np.nan
        #     L_qual = np.nan

        # else:
        #     # Extract the scalar closure time from the matching row
        #     T_qual = float(qual_row["T_qual"].iloc[0])

        #     amplitude_qual = (
        #         wound_radius * np.sqrt(np.pi)
        #         / (2 * np.sqrt(D * T_qual))
        #     )

        #     L_qual = 2 * wound_radius * (1 + 1 / 0.35) 
        

        # print(
        #     f"wN={wN}, L_star={L_star_wN:.3f}, "
        #     f"T_qual={T_qual:.3f}, "
        #     f"A_qual={amplitude_qual:.5f}, "
        #     f"L_qual={L_qual:.3f}"
        # )


        summary_results.append(
            {
                "wN": int(wN),
                #"L_star_BC": L_star_BC,
                #"L_star_sat": L_star_sat,
                "L_star": L_star_wN,
                #"L_qual": L_qual,
                #"criterion": criterion,
            }
        )


    summary_df = pd.DataFrame(summary_results)
    pointwise_df = pd.DataFrame(pointwise_results)



    if not summary_df.empty:
        summary_df.to_csv(output_path("kymo_summary_wN_L.csv"), index=False)
        print("Saved kymo_summary_wN_L.csv")
        #plot_required_domain_sizes(summary_df)

    if not pointwise_df.empty:
        pointwise_df.to_csv(output_path("kymo_pointwise_threshold_test.csv"), index=False)
        print("Saved kymo_pointwise_threshold_test.csv")


    for wN in np.sort(df["wN"].unique()):
        plt.figure()
        subset = pointwise_df[pointwise_df["wN"] == wN]
        plt.plot(subset["L"], subset["Ratio"], label=f"wN={wN}")
        plt.axhline(y=MECH_MEIDS_THRESHOLD, color='r', linestyle='--', label='Threshold')
        plt.xlabel('L')
        plt.ylabel('Ratio of Closure Times')
        plt.yscale('log')
        plt.xlim(30, 100)
        plt.title(f'Closure Time Ratio vs L for wN={wN}')
        plt.legend()
        plt.savefig(output_path(f"kymo_closure_time_ratio_wN_{wN}.pdf"), bbox_inches="tight")
        plt.close()
                

    return summary_df, df, pointwise_df



def make_phase_diagram(
    summary_df: pd.DataFrame,
    closure_df: pd.DataFrame,
    status_df: pd.DataFrame,
    largest_df: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    if summary_df.empty:
        warnings.warn("Skipping phase diagram because quantitative horizon data are missing.")
        return None

    if PHASE_QUANT_COLUMN_1 not in summary_df.columns:
        raise ValueError(f"PHASE_QUANT_COLUMN={PHASE_QUANT_COLUMN_1!r} is not in required_domain_size_summary.")

    quant_points = horizon_points(summary_df, "wN", PHASE_QUANT_COLUMN_1, "L_star")
    qual_points = horizon_points(summary_df, "wN", PHASE_QUANT_COLUMN_2, "L_qual")

    if quant_points.empty:# or qual_points.empty:
        warnings.warn("Skipping phase diagram because at least one horizon has no finite points.")
        return None

    wN_min, wN_max, L_min, L_max = get_axis_limits(
        closure_df,
        status_df,
        summary_df
    )


    x_grid = np.linspace(wN_min, wN_max, N_PHASE_GRID)
    quant_y = interpolate_horizon(quant_points, x_grid, "L_star", "quantitative horizon")
    #qual_y = interpolate_horizon(qual_points, x_grid, "L_qual", "qualitative horizon")

    quant_y = np.clip(quant_y, L_min, L_max)
    #qual_y = np.clip(qual_y, L_min, L_max)

    #print(quant_y, qual_y)

    # Do not let the BC-insensitive-and-closing region begin below the
    # non-closing horizon if noisy/interpolated curves cross.
    top_of_sensitive_region = (quant_y)#, qual_y)

    bottom = np.full_like(x_grid, L_min, dtype=float)
    top = np.full_like(x_grid, L_max, dtype=float)

    # interpolation_df = pd.DataFrame(
    #     {
    #         "wN": x_grid,
    #         #"L_qualitative_horizon": qual_y,
    #         "L_star": quant_y,
    #         "L_qual": qual_y
    #         #"L_closing_BC_insensitive_boundary": top_of_sensitive_region,
    #     }
    # )
    #interpolation_df.to_csv(output_path("phase_diagram_interpolated_horizons.csv"), index=False)

    # combined_points = pd.concat(
    #     [
    #         quant_points.assign(horizon="quantitative", mode=PHASE_QUANT_COLUMN).rename(
    #             columns={"L_quantitative_horizon": "L"}
    #         ),
    #         #qual_points.assign(horizon="qualitative", mode=QUALITATIVE_HORIZON_MODE).rename(
    #         #    columns={"L_qualitative_horizon": "L"}
    #         #),
    #     ],
    #     ignore_index=True,
    # )
    #combined_points.to_csv(output_path("phase_diagram_horizon_points.csv"), index=False)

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

    # ax.fill_between(
    #    x_grid,
    #    qual_y,
    #    top_of_sensitive_region,
    #    color=blue,
    #    alpha=0.30,
    #    zorder=1,
    # )

    ax.fill_between(
       x_grid,
       bottom,
       top_of_sensitive_region,
       color=blue,
       alpha=0.30,
       zorder=1,
    )

    # ------------------------------------------------------------------
    # Region labels
    # ------------------------------------------------------------------
    

    # ax.text(
    #     900, 85,
    #     "A",
    #     ha="center",
    #     va="center",
    #     fontsize=26,
    #     fontweight=600,
    #     color="0.15",
    #     #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    # )

    # ax.text(
    #     1200, 58,
    #     "B",
    #     ha="center",
    #     va="center",
    #     fontsize=26,
    #     fontweight=600,
    #     color="0.15",
    #     #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    # )

    # ax.text(
    #     1600, 38,
    #     "C",
    #     ha="center",
    #     va="center",
    #     fontsize=26,
    #     fontweight=600,
    #     color="0.15",
    #     #bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=2),
    # )
    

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

    
    # ax.plot(
    #     x_grid,
    #     qual_y,
    #     color=gray,
    #     linestyle="-",
    #     linewidth=3.5,
    #     zorder=3,
    # )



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
        quant_points["L_star"],
        s=34,
        facecolor="white",
        edgecolor=dark_blue,
        linewidth=1.2,
        zorder=4,
    )


    ax.scatter(
       qual_points["wN"],
       qual_points["L_qual"],
       s=34,
       marker="s",
       facecolor="white",
       edgecolor=gray,
       linewidth=1.2,
       zorder=4,
    )
    
    '''
    # handles.extend(
    #     [
    #         Line2D([0], [0], color=green, linestyle="-", lw=2.0, marker="o", markerfacecolor="white", label="Quantitative horizon"),
    #         Line2D([0], [0], color=red, linestyle="-", lw=2.0, marker="s", markerfacecolor="white", label="Qualitative horizon"),
    #     ]
    # )
    '''
    
    ax.set_xlim(wN_min, wN_max)
    ax.set_ylim(L_min, 100)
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
    fig.savefig(output_path("phase_diagram_regimes_kymo.pdf"), bbox_inches="tight")
    fig.savefig(output_path("phase_diagram_regimes_kymo.png"), bbox_inches="tight")
    plt.close(fig)

    return # interpolation_df


def main() -> None:
    set_plot_style()

    summary_df, closure_df, pointwise_df = analyze_convergence()
    status_df, largest_df = analyze_closure_status()

    #interpolation_df = make_phase_diagram(summary_df, closure_df, status_df, largest_df)
    make_phase_diagram(summary_df, closure_df, status_df, largest_df)
    
    '''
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
        print(f"Saved phase diagram: {output_path('phase_diagram_regimes_kymo.pdf')}")
        print(f"Saved phase diagram PNG: {output_path('phase_diagram_regimes_kymo.png')}")
        print(f"Saved interpolated horizons: {output_path('phase_diagram_interpolated_horizons_kymo.csv')}")
    '''


if __name__ == "__main__":
    main()

