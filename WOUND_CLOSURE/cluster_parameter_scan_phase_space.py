from itertools import product
import os
import subprocess
from time import time
import cc3d
from pathlib import Path
import numpy as np
import shutil
import Parameters 
import warnings; warnings.filterwarnings("ignore", category=UserWarning, module="cc3d.core.logging")

def get_total_slurm_job_count():
    result = subprocess.run('squeue -u pecenci', shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    num_lines = len(result.stdout.decode().splitlines())
    return(num_lines-1)

def gen_param_file(dir, params):
    """Write a Parameters.py file in `dir` from a dict `params`.

    Values are written using their Python literal representation so booleans,
    strings, numbers, lists, etc. are preserved.
    """
    param_file = dir / "Parameters.py"
    with open(param_file, "w") as f:
        for name, value in params.items():
            f.write(f"{name} = {repr(value)}\n")

def generate_sbatch_string(cc3d_file, job_name='WOUND_HEALING', out_file='simulation_out_Tatooine',
                            err_file='err_file_BIGRED'):
    sbatch_string = f"""#!/bin/sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -J {job_name}
#SBATCH --time=10-00:00:00  # Set a max walltime to 24 hours
#SBATCH --mail-user=pecenci@iu.edu
#SBATCH -A r00128
#SBATCH -o /u/pecenci/WOUND_HEALING/out.txt
#SBATCH -e /u/pecenci/WOUND_HEALING/error.err
python /u/pecenci/WOUND_HEALING/{cc3d_file}
    """
    return sbatch_string

def get_existing_replicates(base_path, prefix):
    """
    Find existing replicate numbers for a parameter combination.
    """
    existing = []

    if not base_path.exists():
        return existing

    for d in base_path.iterdir():
        if d.is_dir() and d.name.startswith(prefix):
            try:
                rep = int(d.name.replace(prefix, ""))
                existing.append(rep)
            except ValueError:
                continue

    return sorted(existing)

MAX_JOBS = 9000
WAIT_TIME = 50  # seconds

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_FILE = SCRIPT_DIR / "Simulation_main.py"

params = {name: getattr(Parameters, name) for name in dir(Parameters) if not name.startswith('__')}
#print(params)
#L = list(np.floor(np.geomspace(60, 300, num=12*3)))
# Boundary condition scan
params["BC"] = [False]  # BC=True means Stretchable BC, False means Solid Adhesive BC

# Non-square scan over wN and L
#wN_values = [653, 843, 1032, 1221, 1410, 1600, 1789]
#L_top_values = [36, 42, 46, 52, 58, 64, 68]

wN_values = [
    653, 716, 780,
    843, 906, 969,
    1032, 1095, 1158,
    1221, 1284, 1347,
    1410, 1473, 1537,
    1600, 1663, 1726,
    1789
]

L_top_values = [
    36, 38, 40,
    42, 42, 44,
    46, 48, 50,
    52, 54, 56,
    58, 60, 62,
    64, 64, 66,
    68
]

# Number of replicate simulations per parameter combination
N = 3

params_scan = {k: v for k, v in params.items() if isinstance(v, list)}
params_fixed = {k: v for k, v in params.items() if not isinstance(v, list)}

combo = []

for wN, L_top in zip(wN_values, L_top_values):

    # 10 even L values below or equal to L_top
    L_values = list(range(L_top, L_top - 2 * 10, -2))

    for L in L_values:
        for BC in params["BC"]:
            combo.append({
                "wN": wN,
                "L": L,
                "BC": BC
            })

print(f"Total number of parameter combinations: {len(combo)}")

runs_root = Path("Runs")
runs_root.mkdir(exist_ok=True)

#combos = product(params['BC'], params['L'])
#combos = product(list([params[i] for i in params])) # creates all combinations of parameters (cartesian product)
#print("here", combos)
sim_folder_list = []
batch_folder_list = []

for c in combo:

    string = ""
    for key in c:       
        string += f"{key}={c[key]}_"

    # detect existing replicates
    existing = get_existing_replicates(runs_root, string)

    if existing:
        start_rep = max(existing) + 1
    else:
        start_rep = 0
        
    print(f"{string} -> existing replicates: {existing}, starting from {start_rep}")       

    for run_id in range(start_rep, start_rep + N):

        dir_folder = ( Path("Runs")/ f"{string}{run_id}") #parameter_tag() ) 


        if dir_folder.exists():
            #for f in dir_folder.iterdir():
            #    if f.is_file():
            #        f.unlink()
            #    elif f.is_dir():
            #        shutil.rmtree(f) #erases subfolders
            shutil.rmtree(dir_folder)
            print(f"Cleared folder {dir_folder}")

        dir_folder.mkdir(parents=True)
        sim_folder = dir_folder / "Simulation_main.py"
        shutil.copy(SIM_FILE, sim_folder)
        sim_folder_list.append(sim_folder)

        params_current = {**params_fixed, **c}
        gen_param_file(dir_folder, params_current)

        batch_file = dir_folder / "BatchCall.sh"
        batch_folder_list.append(batch_file)
        with open(batch_file, mode='w') as f:
            f.write(generate_sbatch_string(sim_folder,
                                            job_name='WOUND_HEALING',
                                              out_file='simulation_out',
                                                err_file='err_file'))
        print(f'path to sim = {sim_folder}')

print(batch_folder_list)
print(f"Submitting {len(batch_folder_list)} jobs")

for file in batch_folder_list:
    while get_total_slurm_job_count() >= MAX_JOBS:
        print(f"Waiting for available slots in queue... Current job count: {get_total_slurm_job_count()}, Max: {MAX_JOBS}")
        time.sleep(WAIT_TIME)
    os.chmod(file, 0o777)
    os.system(f'sbatch {file}')
    print(file)
