# Wound-closure simulation and analysis

This directory contains a two-dimensional CompuCell3D wound-closure model,
SLURM parameter-scan launchers, figure-generation scripts, kymograph tools, and
older exploratory analyses.

The model creates a circular sheet of cells, relaxes it until the domain is
filled, removes the cells nearest the center to make a wound, and applies an
inward force to cells that contact medium. A run records wound area over Monte
Carlo steps (MCS) and can optionally record the complete lattice and radial
cell data.

> This repository is a code snapshot, not a self-contained reproduction
> package. The raw `Files/`, `Files_Kymo/`, `FailedHealing/Runs/`, and cluster
> `Runs/` datasets expected by the analysis scripts are not included. Several
> scripts also contain hard-coded filenames, paths, cluster settings, or
> inconsistent naming conventions. Read **Known required edits** before
> running a workflow.

## Contents

| Location | Purpose |
| --- | --- |
| [`wound_closure.py`](./wound_closure.py) | Main local/cluster simulation. |
| [`parameters.py`](./parameters.py) | Default simulation parameters. |
| [`cluster_parameter_scan_convergence.py`](./cluster_parameter_scan_convergence.py) | SLURM convergence scan over domain size and boundary condition. |
| [`cluster_parameter_scan_phase_space.py`](./cluster_parameter_scan_phase_space.py) | SLURM phase-space scan over wound size and domain size. |
| [`analyses_fig2/`](./analyses_fig2/) | Figure 2 closure-time, phase-diagram, and kymograph scripts. |
| [`analyses_fig3_4/`](./analyses_fig3_4/) | Figure 3 strain fit and Figure 4 mechanistic phase diagram. |

### Simulation

- CompuCell3D and its Python API (`cc3d`)
- NumPy

The safest way to run the model is from the Python environment supplied or
recommended by the installed CompuCell3D version. See README in the parent folder.

### Analysis and visualization

- NumPy
- pandas
- Matplotlib
- SciPy
- Pillow (only for GIF creation)

Some scripts use Python 3.10+ type syntax. Two older scripts in `others/` import
`Path` from `anyio`; they are research snapshots and may require editing to use
`pathlib.Path`.

## Known required edits

Review these items before starting a run.

1. **`parameters.py` capitalization inside the simulation script**

2. **Simulation name inside the cluster scripts**:

   ```python
   SIM_FILE = SCRIPT_DIR / "Simulation_main.py"
   ```

   Change it to
   `SCRIPT_DIR / "wound_closure.py"`

3. **The cluster-specific values must be replaced.** Both launchers contain a
   hard-coded IU username, email address, allocation, absolute `/u/pecenci/...`
   paths, job output paths, and queue query. Edit `get_total_slurm_job_count()`
   and `generate_sbatch_string()` for the target cluster. The `out_file` and
   `err_file` function arguments are currently ignored.

4. **Relative paths depend on the current working directory.** 

5. **Required analysis data is absent.** None of the expected `Files/`,
   `Files_Kymo/`, or `FailedHealing/Runs/` directories is included here. We 
   provide sample data files instead. The full data folders are too large.

6. **Many kymograph scripts select one input through a source-code variable.**
    Change `filename`, `INPUT_FILE`, `ROOT_DIR`, and model constants as
    appropriate. Do not assume that the currently selected example is the
    desired dataset.

## Run one simulation locally

1. Open [`parameters.py`](./parameters.py) and set the desired parameters.
2. In [`wound_closure.py`](./wound_closure.py), decide whether to save lattices
   or radial data.
3. From this directory, run the script with the CompuCell3D Python environment:

   ```powershell
   cd WOUND_CLOSURE
   python wound_closure.py
   ```

On a case-sensitive system, first resolve the `Parameters` capitalization issue
described above.

### Main parameters

| Name | Default | Meaning |
| --- | ---: | --- |
| `L` | `36` | Domain diameter in approximate cell diameters. The domain must be square. Should be an even number. |
| `wN` | `750` | Number of central cells selected for deletion to create the wound. |
| `target_volume` | `100` | Target cell area in lattice pixels. |
| `lambda_volume` | `0.5` | Base volume-constraint strength. |
| `relaxation_mcs` | `30` | Extra MCS after the domain becomes completely filled and before wounding. |
| `force` | `120` | Magnitude of the active force applied at cell-medium boundaries. |
| `t` | `850001` | Maximum number of MCS; the final possible step is `t - 1`. |
| `BC` | `False` | `True`: compliant boundary. `False`: non-compliant boundary. |
| `thick_f`, `thick_w` | `4`, `2` | Fluid and wall boundary thickness used in domain sizing. Do not change these parameters. |

At runtime, `wound_mcs`, `domain_filled`, and `domain_filled_mcs` are updated by
the simulation; they should normally start as `None`, `False`, and `None`.

### Output switches

At the top of [`wound_closure.py`](./wound_closure.py):

```python
SAVE_LATTICE = True
SAVE_FREQUENCY = 1
save_kymograph_data = False
```

- `SAVE_LATTICE=True` writes one uncompressed `.npz` file per selected MCS.
  This can consume a large amount of disk space. Increase `SAVE_FREQUENCY` or
  disable it for parameter scans.
- `save_kymograph_data=True` writes per-cell radial velocity and strain data.
  This is required to build new strain kymographs. This can consume a large amount
  of disk space.

### Local outputs and overwrite behavior

The run writes next to the simulation script:

```text
simulation_results.txt
radial_data.txt              # only when save_kymograph_data=True
Lattice/
  lattice_000000.npz         # only when SAVE_LATTICE=True
  lattice_000001.npz
  ...
```

> Starting a local run overwrites `simulation_results.txt`. If lattice saving
> is enabled, it also deletes all existing `Lattice/lattice_*.npz` files in
> that run directory. Move or rename outputs before starting another local run.

`simulation_results.txt` contains four header lines followed by
`mcs,woundArea`. The simulation stops when one of these conditions is met:

- wound area is exactly zero for three consecutive checks;
- two consecutive 50-MCS mean-area windows show less than 0.5% improvement,
  repeated three times while the wound remains larger than 10 pixels; or
- the maximum MCS `t` is reached.

## Run parameter scans on SLURM

The launchers create a `Runs/` directory in the **current working directory**.
Each run directory receives a copied simulation named `Simulation_main.py`, a
generated `Parameters.py`, and `BatchCall.sh`.

Before submission:

1. Apply cluster fixes from **Known required edits**.
2. Set the parameter lists and replicate count `N` in the chosen launcher.
3. Set `MAX_JOBS` and `WAIT_TIME` for the scheduler policy.
4. Confirm the generated `#SBATCH` account, time, email, output/error paths,
   Python executable, and simulation path.
5. Disable or reduce lattice output for large scans unless it is needed.
6. Test one generated `BatchCall.sh` before submitting the full scan.

Then run one of:

```bash
python cluster_parameter_scan_convergence.py
python cluster_parameter_scan_phase_space.py
```

The scripts submit jobs immediately at module level; importing either script
also executes the scan. They resume numbering after the largest replicate they
find for a parameter prefix.

### Canonical run-folder convention

Use this convention for compatibility with most analyses:

```text
BC=<True|False>_L=<number>_wN=<integer>_<replicate>/
  Parameters.py
  Simulation_main.py
  simulation_results.txt
  radial_data.txt             # optional
```

For example:

```text
BC=False_L=60_wN=843_0/
BC=False_L=60_wN=843_1/
BC=True_L=60_wN=843_0/
```

## Prepare analysis data

Most analysis scripts do not accept command-line paths. They expect data in a
specific directory relative either to the script or to the current working
directory.

### Figure 2 layout

Create the following structure under [`analyses_fig2/`](./analyses_fig2/), or
edit the path constants in the scripts:

```text
analyses_fig2/
  Files/
    BC=False_L=60_wN=843_0/
      simulation_results.txt
    BC=False_L=60_wN=843_1/
      simulation_results.txt
    BC=True_L=60_wN=843_0/
      simulation_results.txt
    closure_times.txt
  Files_Kymo/
    BC=False_L=60_wN=843_0/
      radial_data.txt
    ...
```

### Closure-time table

The statistical scripts expect `closure_times.txt` to be comma-separated with
at least these columns:

```text
BC,wN,L,replicate,closure_time
False,843,60,0,790
True,843,60,0,805
```

Non-closing runs may use `NaN` for `closure_time` where supported.

## Troubleshooting

### `ModuleNotFoundError: No module named 'Parameters'`

Resolve the capitalization mismatch described above and run from the directory
containing both the simulation and parameter module.

### `ModuleNotFoundError: No module named 'cc3d'`

The active Python interpreter is not the CompuCell3D environment. Activate the
correct environment or use its Python executable.