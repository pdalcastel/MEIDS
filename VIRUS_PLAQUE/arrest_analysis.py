from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt



BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "Runs"
    

def parse_parameters(domain_dir):
        match = re.search(r"dim_x=([\d\.]+)_(\d+)", domain_dir.name)
        L,rep = match.groups()      
        return L,rep



def check_arrest(filepath):
    #check last line of file for a zero in the third column
    with open(filepath, "r") as f:
        lines = f.readlines()
        last_line = lines[-1]
        last_line_values = last_line.split()
        #print(f"Last line values: {last_line_values}, Arrested: {float(last_line_values[2]) == 0.0}")   
        return float(last_line_values[2]) == 0.0


def extract_Ta(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()
        last_line = lines[-1]
        last_line_values = last_line.split()
        Ta = float(last_line_values[0])
        return Ta

def calculate_mean_Ta(results, L):
    """
    Calculate the mean Ta for a given L.
    """
    Ta_values = [Ta for _, Ta in results[L]]
    if Ta_values:
        return np.mean(Ta_values)
    else:
        return np.nan

def calculate_std_Ta(results, L):
    """
    Calculate the standard deviation of Ta for arrested runs at a given L.
    """
    Ta_values = [Ta for _, Ta in results[L]]

    if len(Ta_values) > 1:
        return np.std(Ta_values, ddof=1)
    else:
        return np.nan


def plot_results(counter, results, max_rep, min_L):
    """
    Plot:
    1. Final counter value for each L.
    2. Mean Ta over the arrested runs for each L.
    """

    # Sort L values numerically
    L_values = sorted(counter.keys(), key=float)

    # Final counter values
    counter_values = [counter[L]/max_rep for L in L_values] # Normalize by max_rep

    '''
    # Mean Ta for each L
    mean_Ta_list = []
    std_Ta_list = []
    for L in L_values:
        mean_Ta_list.append(calculate_mean_Ta(results, L))
        std_Ta_list.append(calculate_std_Ta(results, L))
    '''

    Ta_data = []
    for L in L_values:
        Ta_values = [Ta for _, Ta in results[L]]
        Ta_data.append(Ta_values)


    # Convert L to numeric values for plotting
    L_numeric = np.array([float(L) for L in L_values])


    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 4),
        gridspec_kw={"width_ratios": [1, 2, 2]},
        constrained_layout=True
    )

    # ---------------------------------------------------------
    # Panel 1: final counter value
    # ---------------------------------------------------------
    axes[0].plot(
        L_numeric,
        counter_values,
        marker="o",
        linestyle="-",
        linewidth=1,
        color="black"
    )

    axes[0].set_xlabel("Domain size $L$")
    axes[0].set_ylabel("Arrest probability")
    axes[0].set_title("Arrest probability")

    # ---------------------------------------------------------
    # Panel 2: mean Ta
    # ---------------------------------------------------------
    box_widths = 0.08 * L_numeric
    axes[1].boxplot(
        Ta_data,
        positions=L_numeric,
        widths=box_widths
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Domain size $L$")
    axes[1].set_ylabel(r"Time to arrest $T_a$")
    axes[1].set_title(r"Time to arrest $T_a$")


    # ---------------------------------------------------------
    # Panel 3: mean Ta (without outliers)
    # ---------------------------------------------------------


    axes[2].boxplot(
        Ta_data,
        positions=L_numeric,
        widths=0.10 * L_numeric,
        showfliers=False
    )

    axes[2].set_xscale("log")
    axes[2].set_xlabel("Domain size $L$")
    axes[2].set_ylabel(r"Time to arrest $T_a$")
    axes[2].set_title(r"Time to arrest $T_a$ (without outliers)")



    plt.show()
    fig.savefig(BASE_DIR / "arrest_analysis.png", dpi=300)
    


    
results = {}
counter = {}
max_rep = 0

for domain_dir in sorted(RUNS_DIR.glob("dim_x=*_*")):
        #print(f"\nProcessing {domain_dir.name}")

        L,rep = parse_parameters(domain_dir)
        if int(rep) > max_rep:
            max_rep = int(rep)

        file = RUNS_DIR / domain_dir / "output.txt"

        if not file.exists():
            print(f"Missing file in {domain_dir.name}")
            continue


        key = L
        if key not in results:
            results[key] = []
        if key not in counter:
            counter[key] = 0
        if check_arrest(file):
            Ta = extract_Ta(file)
            results[key].append((L,Ta))
            counter[key] += 1


MIN_L = 400
plot_results(counter, results, max_rep, min_L=MIN_L)



    