from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import re


# -----------------------------
# Configuration
# -----------------------------
AVG_ROOT = Path("Files") / "Averages"

CLOSURE_THRESHOLD = 0.0   # wound considered closed when mean <= this


# -----------------------------
# Helper functions
# -----------------------------
def parse_parameters(folder_name):
    """
    Extract BC, L, wN from folder name.

    Example:
    BC=True_L=600.0_wN=1600
    """

    match = re.match(r"BC=(True|False)_L=([\d\.]+)_wN=(\d+)", folder_name)

    if not match:
        return None

    BC, L, wN = match.groups()

    return BC, float(L), int(wN)


def compute_closure_time(filepath):
    """
    Return the MCS where wound closes.
    """
    mean = sem = None
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("mean_closure_mcs"):
                mean = float(line.strip().split(",")[1])
            elif line.startswith("sem_closure_mcs"):
                sem = float(line.strip().split(",")[1])
    if mean is None or sem is None:
        raise ValueError(f"No mean/sem found in {filepath}")
    
    return mean, sem
    



# -----------------------------
# Collect data
# -----------------------------
results = {}

for param_dir in AVG_ROOT.iterdir():

    if not param_dir.is_dir():
        continue

    parsed = parse_parameters(param_dir.name)

    if parsed is None:
        continue

    BC, L, wN = parsed

    avg_file = param_dir / "simulation_results_averages.txt"

    if not avg_file.exists():
        print(f"Missing file in {param_dir.name}")
        continue

    closure_time, sem = compute_closure_time(avg_file)


    if closure_time is None:
        print(f"No closure detected in {param_dir.name}")
        continue

    key = (BC, wN)

    if key not in results:
        results[key] = []

    results[key].append((L, closure_time, sem))

# # -----------------------------
# # Plot
# # -----------------------------
# plt.figure()

# markers = ['^', 'v', 'D', '*', 'p', 'h']  # different markers for each (BC, wN) combination

# for i, ((BC, wN), values) in enumerate(results.items()):

#     values.sort()

#     L_vals = [v[0] for v in values]
#     times = [v[1] for v in values]
#     sem = [v[2] for v in values]

#     bc_label = "Fluid" if BC == "True" else "Solid"
#     label = f"BC={bc_label}, wN={wN}"

#     marker = markers[i % len(markers)]
#     plt.plot(L_vals, times, marker=marker, linestyle='-', linewidth=1 , markersize=5)#, label=label)
#     plt.errorbar(L_vals, times, yerr=sem, fmt='none', capsize=3, ecolor='black')

# plt.xlabel("Domain size L")
# plt.tick_params(labelsize=20)
# plt.ylabel("Time to closure (MCS)")
# plt.title("Wound closure time vs domain size")

# plt.legend()
# plt.grid()

# plt.tight_layout()
# plt.show()

# -----------------------------
# Plot
# -----------------------------
import matplotlib as mpl

# Publication-style defaults
mpl.rcParams.update({
    "figure.figsize": (7.0, 4.8),
    "figure.dpi": 150,
    "savefig.dpi": 600,

    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,

    "axes.linewidth": 1.1,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,

    "legend.frameon": False,
})

fig, ax = plt.subplots()

# Use redundant visual cues: color, marker, and line style
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # colorblind-safe palette
markers = ["o", "s", "^", "D"]
linestyles = ["-", "--", "-.", ":"]

for i, ((BC, wN), values) in enumerate(sorted(results.items())):

    values.sort()

    L_vals = np.array([v[0] for v in values])
    times = np.array([v[1] for v in values])
    sem = np.array([v[2] for v in values])

    bc_label = "Fluid BC" if BC == "True" else "Solid BC"
    label = f"{bc_label}, $w_N={wN}$"

    ax.errorbar(
        L_vals,
        times,
        yerr=sem,
        label=label,
        color=colors[i % len(colors)],
        marker=markers[i % len(markers)],
        linestyle=linestyles[i % len(linestyles)],
        linewidth=1.8,
        markersize=5.5,
        markerfacecolor="white",
        markeredgewidth=1.2,
        capsize=3,
        capthick=1.0,
        elinewidth=1.0,
    )

ax.set_xlabel(r"$L$ [cell diameter]")
ax.set_ylabel(r"$T_c$ [MCS]")
ax.set_title("Convergence analysis of the boundary condition type")

# Add vertical reference lines for large wound
L_ref_large = 100
y_min = 0
y_max = 1280

ax.vlines(
    x=L_ref_large,
    ymin=y_min,
    ymax=y_max,
    color="gray",
    linestyle=":",
    linewidth=1.5,
    alpha=0.8,
)

# Add vertical reference lines for small wound 
L_ref_small = 80
y_min = 0
y_max = 772

ax.vlines(
    x=L_ref_small,
    ymin=y_min,
    ymax=y_max,
    color="gray",
    linestyle=":",
    linewidth=1.5,
    alpha=0.8,
)


# Light grid, not visually dominant
#ax.grid(True, which="major", linewidth=0.6, alpha=0.35)
ax.set_axisbelow(True)
plt.ylim(400, 2000)

# Remove top/right spines for cleaner publication style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Better legend
ax.legend(
    loc="best",
    handlelength=2.8,
    borderaxespad=0.6,
)

fig.tight_layout()

# Save publication-friendly versions
fig.savefig("wound_closure_vs_domain_size.pdf", bbox_inches="tight")
#fig.savefig("wound_closure_vs_domain_size.png", bbox_inches="tight", dpi=600)

plt.show()