from pathlib import Path
import numpy as np
import re
from collections import defaultdict

# -----------------------------
# Configuration
# -----------------------------
RUNS_ROOT = Path("Files")
AVG_ROOT = RUNS_ROOT / "Averages"
PAD_VALUE = 0.0
target_volume = 100

# -----------------------------
# Helper functions
# -----------------------------
def parse_parameters(folder_name):
    """
    Extract BC, L, wN and replicate number from folder name.

    Example:
    BC=True_L=600.0_wN=1600_0
    """
    match = re.match(r"BC=(True|False)_L=([\d\.]+)_wN=(\d+)_(\d+)", folder_name)

    if not match:
        return None

    BC, L, wN, rep = match.groups()

    key = f"BC={BC}_L={L}_wN={wN}"
    rep = int(rep)

    return key, rep


def load_run(filepath):
    """
    Load a single simulation_results.txt file,
    cut at wound creation, and rebase MCS to 0.
    """

    with open(filepath, "r") as fp:
        lines = fp.readlines()

    # extract wound creation time
    wound_made_mcs = 0
    for line in lines:
        if line.startswith("# Wound created at mcs:"):
            wound_made_mcs = int(line.split(":", 1)[1].strip())
            break

    header_length = 4
    total_skip = header_length + wound_made_mcs

    data = np.loadtxt(filepath, delimiter=",", skiprows=total_skip)

    # ensure 2D shape (important if only one row)
    data = np.atleast_2d(data)

    if data.shape[1] != 2:
        raise ValueError(f"{filepath} has wrong format")

    # rebase MCS so wound starts at 0
    data[:, 0] -= data[0, 0]

    return data


def pad_runs(runs):
    """
    Pad runs to the same maximum MCS using PAD_VALUE.
    """

    max_mcs = int(max(run[-1, 0] for run in runs))
    padded = []

    for run in runs:
        last_mcs = int(run[-1, 0])

        if last_mcs < max_mcs:
            pad_mcs = np.arange(last_mcs + 1, max_mcs + 1)
            pad_vals = np.full_like(pad_mcs, PAD_VALUE)

            run = np.vstack((run, np.column_stack((pad_mcs, pad_vals))))

        padded.append(run)

    return np.stack(padded)


def compute_statistics(padded_runs):
    """
    Compute mean, std, sem across replicates.
    """

    wound_areas = padded_runs[:, :, 1]
    n_runs = padded_runs.shape[0]

    mean = np.mean(wound_areas, axis=0)
    std = np.std(wound_areas, axis=0, ddof=1) if n_runs > 1 else np.zeros_like(mean)
    sem = std / np.sqrt(n_runs) if n_runs > 0 else np.zeros_like(mean)

    return mean, std, sem


def save_averages(key, mcs, mean, std, sem, n_runs):
    """
    Save averaged data to file.
    """

    out_dir = AVG_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "wound_area_mcs_averages.txt"

    with open(out_file, "w") as f:

        f.write(f"# Parameter set: {key}\n")
        f.write(f"# replicates={n_runs}\n")
        f.write(f"# targetVolume={target_volume}\n")
        f.write(f"# padded_with={PAD_VALUE}\n")
        f.write("# Columns: mcs, mean, std, sem (all normalized)\n")

        for i in range(len(mcs)):
            f.write(
                f"{int(mcs[i])},"
                f"{mean[i] / target_volume},"
                f"{std[i] / target_volume},"
                f"{sem[i] / target_volume}\n"
            )

    print(f"Saved averages → {out_file}")


# -----------------------------
# Main
# -----------------------------
runs_by_param = defaultdict(list)

for run_dir in RUNS_ROOT.iterdir():

    if not run_dir.is_dir():
        continue

    # skip Averages folder itself
    if run_dir.name == "Averages":
        continue

    parsed = parse_parameters(run_dir.name)

    if parsed is None:
        print(f"Skipping {run_dir.name}")
        continue

    key, rep = parsed

    filepath = run_dir / "simulation_results.txt"

    if not filepath.exists():
        print(f"Missing simulation_results.txt in {run_dir.name}")
        continue

    runs_by_param[key].append((rep, filepath))


# -----------------------------
# Process each parameter set
# -----------------------------
for key, run_files in runs_by_param.items():

    print(f"\nProcessing {key}")

    # sort by replicate number
    run_files.sort(key=lambda x: x[0])

    runs = []

    for rep, filepath in run_files:
        print(f"  Loading replicate {rep}")
        data = load_run(filepath)
        runs.append(data)

    if len(runs) == 0:
        print("  Skipping (no runs)")
        continue

    padded = pad_runs(runs)

    mcs = padded[0, :, 0]
    mean, std, sem = compute_statistics(padded)

    save_averages(key, mcs, mean, std, sem, len(runs))


print("\nAll averages computed.")