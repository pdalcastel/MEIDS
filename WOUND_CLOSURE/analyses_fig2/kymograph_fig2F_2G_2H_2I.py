import re

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# PARAMETERS
# =========================
RADIAL_BIN_WIDTH = 1   # cell diameters
MCS_STEP = 10           # subsampling
ROOT_DIR = Path("Files_Kymo")    # change if needed
target_volume = 100
cell_diameter = (target_volume/np.pi)**0.5*2 # in pixels

OUT_ROOT = ROOT_DIR / "Averages" / "Kymographs"
#VEL_DIR = OUT_ROOT / "Velocity"
#STR_DIR = OUT_ROOT / "Strain"

#VEL_DIR.mkdir(parents=True, exist_ok=True)
#STR_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# LOAD FILE
# =========================
def parse_parameters(folder_name):
    """
    Extract BC, L, wN and replicate number from folder name.

    Example folder:
    BC=True_L=600.0_wN=1600_0

    Returns:
        BC, L, wN, rep
    """

    match = re.match(r"BC=(True|False)_L=([\d\.]+)_wN=(\d+)_(\d+)$", folder_name)

    if not match:
        return None

    BC, L, wN, rep = match.groups()

    L = float(L)
    wN = int(wN)
    rep = int(rep)

    return BC, L, wN, rep

def load_radial_file(filepath):

    meta = {}
    data = []


    with open(filepath, "r") as f:
        for line in f:

            if line.startswith("#"):
                if "=" in line:
                    try:
                        k, v = line[1:].strip().split("=")
                        meta[k.strip()] = v.strip()
                    except:
                        pass
                continue

            parts = line.strip().split(",")
            if len(parts) < 9:
                continue

            mcs = int(parts[0])
            cell_id = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            v_rad = float(parts[4])
            r = float(parts[5])/cell_diameter # convert to cell diameters
            volume = float(parts[6])
            strain = float(parts[8])

            data.append([mcs, cell_id, x, y, v_rad, r, volume, strain])

    return meta, np.array(data, dtype=float)


# =========================
# WOUND MCS
# =========================
def get_wound_mcs(filepath):

    with open(filepath, "r") as f:
        for line in f:
            if "wound created at mcs" in line:
                try:
                    return int(line.split("=")[1])
                except:
                    pass
    return 0


# =========================
# KYMOGRAPH BUILDER
# =========================
def build_kymograph(data, L, value_index):

    mcs_vals = np.unique(data[:, 0].astype(int))
    mcs_vals = mcs_vals[mcs_vals >= 0]
    mcs_vals = mcs_vals[::MCS_STEP]

    max_r = np.max(data[:, 5])
    n_bins = int(max_r // RADIAL_BIN_WIDTH) + 1

    kymo = np.zeros((len(mcs_vals), n_bins))
    counts = np.zeros((len(mcs_vals), n_bins))

    mcs_to_i = {mcs: i for i, mcs in enumerate(mcs_vals)}

    for row in data:

        mcs = int(row[0])
        if mcs not in mcs_to_i:
            continue

        ti = mcs_to_i[mcs]

        r = row[5]
        bin_i = int(r // RADIAL_BIN_WIDTH)

        val = row[value_index]

        kymo[ti, bin_i] += val
        counts[ti, bin_i] += 1

    kymo = np.divide(kymo, counts, out=np.zeros_like(kymo), where=counts > 0)

    return kymo, counts, mcs_vals


# =========================
# SAVE KYMOGRAPH DATA
# =========================
def save_kymograph_data(kymo, counts, mcs_vals, outpath):
    """
    Save the numerical kymograph to CSV.

    Rows    -> time (MCS since wound)
    Columns -> radial distance (cell diameters)

    Empty bins are written as NaN.
    """

    kymo_out = np.where(counts > 0, kymo, np.nan)

    radial_bins = np.arange(kymo.shape[1]) * RADIAL_BIN_WIDTH

    with open(outpath, "w") as f:

        # header row
        header = ["MCS"]
        header.extend([f"{r:.3f}" for r in radial_bins])
        f.write(",".join(header) + "\n")

        # data
        for i, mcs in enumerate(mcs_vals):

            row = [str(int(mcs))]

            for val in kymo_out[i]:
                if np.isnan(val):
                    row.append("")
                else:
                    row.append(f"{val:.8f}")

            f.write(",".join(row) + "\n")


# =========================
# PLOTTING
# =========================
def plot_kymograph(kymo, counts, mcs_vals, title, outpath, vmin, vmax):

    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad(color="white")


    kymo_masked = np.ma.masked_where(counts == 0, kymo)
    #kymo_masked = np.ma.masked_where((kymo_masked >= -0.01) & (kymo_masked <= 0.01), kymo_masked)  # mask zero values


    extent = [
        0,
        kymo.shape[1] * RADIAL_BIN_WIDTH,
        mcs_vals[-1],
        mcs_vals[0]
    ]

    plt.figure()

    plt.imshow(
        kymo_masked,
        aspect="auto",
        extent=extent,
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    # ensure time starts at top = 0
    #plt.gca().invert_yaxis()

    plt.xlabel("Radial distance (cell diameter)", fontsize=20)
    plt.ylabel("Time (mcs)", fontsize=20)
    plt.title(title, fontsize=20)
    cbar = plt.colorbar(label=title)
    cbar.ax.tick_params(labelsize=15)
    plt.tick_params(axis="both", labelsize=20)

    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


# =========================
# PROCESS FILE
# =========================
def process_file(filepath):

    meta, data = load_radial_file(filepath)
    wound_mcs = get_wound_mcs(filepath)
    BC, L, wN, rep = parse_parameters(filepath.parent.name)


    OUT_ROOT=ROOT_DIR / "Averages" / f"BC={BC}_L={L}_wN={wN}"
    #make directory Averages if it does not exist yet
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # SHIFT TIME: wound = 0
    # -------------------------
    data[:, 0] = data[:, 0] - wound_mcs

    # -------------------------
    # VELOCITY KYMOGRAPH
    # -------------------------
    #vel_kymo, vel_counts, mcs_vals = build_kymograph(data, L, value_index=4)
    #save_kymograph_data(vel_kymo,vel_counts,mcs_vals,OUT_ROOT / f"velocity_{rep}.txt")

   
    
    '''
    plot_kymograph(
        vel_kymo,
        vel_counts,
        mcs_vals,
        "Radial Velocity",
        f"{OUT_ROOT}/velocity_{rep}.png",
        -0.3,
        0.7
    )
    '''

    # -------------------------
    # STRAIN KYMOGRAPH
    # -------------------------
    #find L from header of radial_data.txt
    L = float(meta["Domain: L"])

    str_kymo, str_counts, mcs_vals = build_kymograph(data, L, value_index=7)
    save_kymograph_data(str_kymo, str_counts, mcs_vals, OUT_ROOT / f"strain_kymo_{rep}.txt")

    plot_kymograph(
        str_kymo,
        str_counts,
        mcs_vals,
        "Strain",
        OUT_ROOT / f"strain_kymo_{rep}.png",
        -0.4,
        1.2
    )


# =========================
# RUN ALL FILES
# =========================
if __name__ == "__main__":
    for run_dir in ROOT_DIR.iterdir():

        if not run_dir.is_dir():
            continue

        parsed = parse_parameters(run_dir.name)

        if parsed is None:
            print(f"Skipping {run_dir.name}")
            continue

        BC, L, wN, rep = parsed

        filepath = run_dir / "radial_data.txt"
        #filepath = ROOT_DIR / "radial_data.txt"

        #if not filepath.exists():
            #print(f"Missing radial_data.txt in {run_dir.name}")
            #continue

        print(f"Processing BC={BC}, L={L}, wN={wN}, replicate={rep}")
        process_file(filepath)

        #files = list(ROOT_DIR.rglob("radial_data.txt"))

        #for f in files:
        #    print("Processing:", f)
        #    process_file(f)