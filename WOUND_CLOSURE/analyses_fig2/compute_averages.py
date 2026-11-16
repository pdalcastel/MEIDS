from pathlib import Path
import numpy as np
import re
from collections import defaultdict
#from Parameters import *   # only using this for target_volume normalisation


## this script computes the mean wound area (over replicates) for each mcs
## for each parameter set (BC, L, wN)
## data is saved in Averages/BC=..._L=..._wN=.../simulation_results_averages.txt


# -----------------------------
# Configuration
# -----------------------------
RUNS_ROOT = Path("Files")
AVG_ROOT =  RUNS_ROOT / "Averages"
PAD_VALUE = 0.0
target_volume=100

# -----------------------------
# Helper functions
# -----------------------------
def parse_parameters(folder_name):
    """
    Extract BC, L, wN and replicate number from folder name.

    Example folder:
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
    Load a single simulation_results.txt file
    """

    with open(filepath, "r") as fp:
        lines = fp.readlines()

    wound_made_mcs = 0
    for line in lines:
        if line.startswith("# Wound created at mcs:"):
            wound_made_mcs = int(line.split(":", 1)[1].strip())
            break

    header_length = 4
    total_skip = header_length + wound_made_mcs

    data = np.loadtxt(filepath, delimiter=",", skiprows=total_skip)

    # rebase MCS so wound starts at 0
    data[:, 0] -= data[0, 0]

    if data.shape[1] != 2:
        raise ValueError(f"{filepath} has wrong format")

    return data




def compute_statistics(runs):
    """
    Compute the first time when wound size is zero for each replicate.
    Returns a 1D list of closure times.
    """
    closure_times = []
    for replicate in runs:
        # replicate is 2D: time x (mcs, wound_size)
        wound_sizes = replicate[:, 1]  # assuming column 1 is wound size
        # find first index where wound_size <= 0
        closed_indices = np.where(wound_sizes <= 0)[0]
        if len(closed_indices) > 0:
            first_closed_idx = closed_indices[0]
            closure_time = replicate[first_closed_idx, 0]  # mcs
            closure_times.append(closure_time)
        else:
            closure_times.append(np.nan)  # or None, if no closure
    
    avg = np.nanmean(closure_times)
    sem = np.nanstd(closure_times, ddof=1) / np.sqrt(len(closure_times)) if len(closure_times) > 1 else np.nan
    return avg, sem

def save_averages(key, closure_time, sem):

    out_dir = AVG_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "simulation_results_averages.txt"

    with open(out_file, "w") as f:

        f.write(f"# Parameter set: {key}\n")
        f.write("# Closure time statistics\n")
        f.write("mean_closure_mcs,"
                f"{closure_time}\n")
        f.write("sem_closure_mcs,"
                f"{sem}\n")

    print(f"Saved averages → {out_file}")


# -----------------------------
# Main
# -----------------------------
runs_by_param = defaultdict(list)

for run_dir in RUNS_ROOT.iterdir():

    if not run_dir.is_dir():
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

    if len(runs) < 1:
        print("  Skipping (no runs)")
        continue


    closure_time, sem = compute_statistics(runs)

    # Compute statistics on closure times
    closure_time = np.array(closure_time)

    save_averages(key, closure_time, sem)


print("\nAll averages computed.")