
# merged_convergence_analysis.py
# This script plots the p-value panels for BC and saturation tests.
#
# Merged BC-equivalence and saturation analysis.
# Automatically processes all available wN values found in closure_times.txt.
#
# Outputs:
#   panel_bc_difference_wN_<wN>.pdf
#   panel_saturation_test_wN_<wN>.pdf
#   required_domain_size_BC.pdf
#   required_domain_size_saturation.pdf
#   required_domain_size_final.pdf
#   required_domain_size_summary.csv
#
# NOTE:
# This is a merged framework based on your two scripts.
# The statistical formulas are preserved conceptually, but you should compare
# against your original scripts after first run to verify identical output.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import t

# -----------------------------
# Configuration
# -----------------------------

HALF_WINDOW = 2

ACCEPTANCE_TH = 0.05

DELTA_BC = 0.05 #0.01      # relative equivalence margin for BC test
DELTA_SAT = 0.1     # saturation threshold

BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "Files" / "closure_times.txt"


# -----------------------------
# Helpers
# -----------------------------

def tost_pvalue(d, se, delta, df):
    t1 = (d + delta) / se
    t2 = (d - delta) / se

    p1 = 1 - t.cdf(t1, df)
    p2 = t.cdf(t2, df)

    return np.maximum(p1, p2)


def first_persistently_significant_L(L_values, p_values, threshold=0.05):
    below = np.asarray(p_values) < threshold

    for i in range(len(below)):
        if np.all(below[i:]):
            return L_values[i]

    return np.nan


def set_plot_style():
    mpl.rcParams.update({
        "figure.figsize": (3, 2.45),
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
    })


# -----------------------------
# Load data
# -----------------------------

df = pd.read_csv(INPUT_FILE)

wN_values = np.sort(df["wN"].unique())

summary_results = []

set_plot_style()

# -----------------------------
# Loop over all wN
# -----------------------------

for wN in wN_values:

    df_wN = df[df["wN"] == wN]

    L_values = np.sort(df_wN["L"].unique())
    fit_L_values = L_values[HALF_WINDOW:-HALF_WINDOW]

    central_values = {}

    # =========================================================
    # LOCAL FITS FOR BOTH BC TYPES
    # =========================================================

    for bc in df_wN["BC"].unique():

        df_BC = df_wN[df_wN["BC"] == bc]

        for L0 in fit_L_values:

            idx = np.where(L_values == L0)[0][0]

            start = max(0, idx - HALF_WINDOW)
            stop = min(len(L_values), idx + HALF_WINDOW + 1)

            L_window = L_values[start:stop]

            df_combined = df_BC[df_BC["L"].isin(L_window)]

            x = df_combined["L"].to_numpy() - L0
            y = df_combined["closure_time"].to_numpy()

            N = len(y)

            if N < 3:
                continue

            popt, pcov = np.polyfit(x, y, deg=1, cov=True)

            m = popt[0]
            c = popt[1]

            fit_df = N - 2

            var_m = pcov[0, 0]
            var_c = pcov[1, 1]
            cov_mc = pcov[0, 1]

            r = (m * L0) / c

            var_r = (
                (L0 / c) ** 2 * var_m
                + ((m * L0) / (c ** 2)) ** 2 * var_c
                - 2 * (L0 / c) * ((m * L0) / (c ** 2)) * cov_mc
            )

            var_r = max(var_r, 0)

            central_values[(bc, L0)] = {
                "closure": c,
                "closure_error": np.sqrt(var_c),
                "fit_df": fit_df,
                "relative_slope": r,
                "relative_slope_error": np.sqrt(var_r),
            }

    # =========================================================
    # BC DIFFERENCE TEST
    # =========================================================

    bc_values = list(df_wN["BC"].unique())

    if len(bc_values) != 2:
        continue

    bc_a, bc_b = bc_values

    bc_p_values = []

    for L0 in fit_L_values:

        A = central_values[(bc_a, L0)]
        B = central_values[(bc_b, L0)]

        diff = A["closure"] - B["closure"]

        sem_diff = np.sqrt(
            A["closure_error"]**2 +
            B["closure_error"]**2
        )

        diff_df = (
            (A["closure_error"]**2 + B["closure_error"]**2)**2
            /
            (
                A["closure_error"]**4 / A["fit_df"]
                +
                B["closure_error"]**4 / B["fit_df"]
            )
        )

        delta_rel = (
            DELTA_BC
            * (A["closure"] + B["closure"])
            / 2
        )

        p = tost_pvalue(
            diff,
            sem_diff,
            delta_rel,
            diff_df,
        )

        bc_p_values.append(p)

    bc_p_values = np.asarray(bc_p_values)

    L_star_BC = first_persistently_significant_L(
        fit_L_values,
        bc_p_values,
        ACCEPTANCE_TH,
    )

    fig, ax = plt.subplots(figsize=(3,1.5))

    ax.plot(
        fit_L_values,
        bc_p_values,
        marker="o",
        markersize=4,
        markerfacecolor="white",
        #color="#cc79a7",
        color="black"
    )

    ax.set_xlim(40,120)
    ax.tick_params(axis="both", labelsize=12)   

    ax.axhline(
        ACCEPTANCE_TH,
        linestyle="--",
        color="gray",
        label=fr"$p<{ACCEPTANCE_TH}$",
    )

    if not np.isnan(L_star_BC):
        ax.axvline(
            L_star_BC,
            linestyle="-.",
            color="gray",
            label=fr"$L^*={L_star_BC:.0f}$",
        )

    ax.legend(fontsize=10)
    #ax.legend(title=fr"$w_N={wN}$")
    fig.tight_layout()
    fig.savefig(BASE_DIR / f"panel_bc_difference_wN_{wN}.png")
    plt.close(fig)

    # =========================================================
    # SATURATION TEST
    # =========================================================

    saturation_thresholds = []

    fig, ax = plt.subplots(figsize=(3,1.5))

    for bc in bc_values:

        p_sat = []

        for L0 in fit_L_values:

            result = central_values[(bc, L0)]

            p = tost_pvalue(
                result["relative_slope"],
                result["relative_slope_error"],
                DELTA_SAT,
                result["fit_df"],
            )

            p_sat.append(p)

        p_sat = np.asarray(p_sat)

        local_threshold = first_persistently_significant_L(
            fit_L_values,
            p_sat,
            ACCEPTANCE_TH,
        )

        saturation_thresholds.append(local_threshold)


        label = "Non-Compliant" if bool(bc) else "Compliant"
        color = "#0072b1" if bool(bc) else "#009e73"

        ax.plot(
            fit_L_values,
            p_sat,
            marker="o",
            markerfacecolor="white",
            label=label,
            color=color
        )
        ax.tick_params(axis="both", labelsize=12)

        ax.set_xlim(40,120)

    valid = [x for x in saturation_thresholds if not np.isnan(x)]

    L_star_sat = max(valid) if len(valid) else np.nan

    ax.axhline(
        ACCEPTANCE_TH,
        linestyle="--",
        color="gray",
    )

    if not np.isnan(L_star_sat):
        ax.axvline(
            L_star_sat,
            linestyle="-.",
            color="gray",
            label=fr"$L^*={L_star_sat:.0f}$",
        )

    ax.legend(fontsize=10)
    #ax.legend(title=fr"$w_N={wN}$")

    fig.tight_layout()
    fig.savefig(BASE_DIR / f"panel_saturation_test_wN_{wN}.png")
    plt.close(fig)

    # =========================================================
    # SUMMARY STORAGE
    # =========================================================

    L_final = np.nanmax([L_star_BC, L_star_sat])

    criterion = (
        "SAT"
        if L_star_sat >= L_star_BC
        else "BC"
    )

    summary_results.append({
        "wN": wN,
        "L_star_BC": L_star_BC,
        "L_star_sat": L_star_sat,
        "L_star_final": L_final,
        "criterion": criterion,
    })

# =============================================================
# SUMMARY TABLE
# =============================================================

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    BASE_DIR / "required_domain_size_summary.csv",
    index=False,
)

# =============================================================
# PLOT 1: BC
# =============================================================

fig, ax = plt.subplots()

ax.plot(
    summary_df["wN"],
    summary_df["L_star_BC"],
    "o",
)

ax.set_xlabel(r"$w_N$")
ax.set_ylabel(r"$L^*_{BC}$")

fig.tight_layout()
fig.savefig(BASE_DIR / "required_domain_size_BC.pdf")
plt.close(fig)

# =============================================================
# PLOT 2: SATURATION
# =============================================================

fig, ax = plt.subplots()

ax.plot(
    summary_df["wN"],
    summary_df["L_star_sat"],
    "o",
)

ax.set_xlabel(r"$w_N$")
ax.set_ylabel(r"$L^*_{sat}$")

fig.tight_layout()
fig.savefig(BASE_DIR / "required_domain_size_saturation.pdf")
plt.close(fig)

# =============================================================
# PLOT 3: FINAL
# =============================================================

fig, ax = plt.subplots()

for _, row in summary_df.iterrows():

    marker = "o" if row["criterion"] == "SAT" else "s"

    ax.plot(
        row["wN"],
        row["L_star_final"],
        marker=marker,
        linestyle="None",
    )

ax.set_xlabel(r"$w_N$")
ax.set_ylabel(r"$L^*$")

fig.tight_layout()
fig.savefig(BASE_DIR / "required_domain_size_final.pdf")
plt.close(fig)

print(summary_df)
