# Liveshared Code for Kymograph analysis 
# Goal: to fit a signal propagation curve of the strain in the kymograph data file

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, minimize_scalar, brentq
from scipy.special import erfc, erfcinv
from scipy.stats import linregress, spearmanr

@dataclass(frozen=True)
class Config:
    """Configuration for the kymograph strain analysis pipeline."""
    kymograph_saturation_threshold: float = 0.3
    """Maximum strain value used to clip the kymograph display.

    Values larger than this are set to this threshold so the plot remains
    readable and emphasizes the propagation front rather than extreme peaks.
    """
    n_modes: int = 140
    """Number of Fourier series terms to use in the finite-length model.

    The theoretical model uses a truncated Fourier series (odd modes only)
    to approximate the finite-length step response. Increasing `n_modes`
    improves the approximation accuracy at the cost of additional
    computation. The default 140 strikes a balance between accuracy and
    performance for typical kymograph resolutions.
    """
    D_initial_guess: float = 0.1
    """Initial guess for the diffusion-like coefficient `D` used in fitting.

    This value is used as the starting point (and displayed default) when
    evaluating the theoretical propagation model and when seeding optimizers.
    Units follow the normalization of the input kymograph time/space axes;
    adjust this guess if the optimizer has trouble converging for your data.
    """


#filename = "strain_0_wN=1600_L=100" #- dubious
#filename = "strain_1_wN=843_L=60" #- dubious
#filename = "strain_2_wN=843_L=100" #- MEIDS

filename = "strain_4_wN=1600_L=60" #- fitting doesnt work, set sat_thresh to 0.5
# filename = "strain_kymo"


def load_data(file_path: Path) -> pd.DataFrame:
    """Load kymograph data from a CSV file."""
    dataset = pd.read_csv(file_path)
    time = dataset['MCS'].to_numpy()
    x = dataset.columns[1:].to_numpy().astype(float)
    strain = dataset.iloc[:, 1:].to_numpy()

    return dataset, time, x, strain


def remove_baseline_and_normalize(strain: np.ndarray, time: np.ndarray) -> np.ndarray:
    """This function removes the early time points before the opening of the wound"""
    baseline_duration = np.argmax(np.isnan(strain[:, 0]))
    # baseline_mean = np.mean(strain[baseline_duration-1, :]) #this is the average baseline strain before wound opening
    # baseline_std = np.std(strain[baseline_duration-1, :])
    baseline_mean = np.mean(strain[baseline_duration-int(0.6*baseline_duration+0.5):baseline_duration-1, :]) #this is the average baseline strain before wound opening
    baseline_std = np.std(strain[baseline_duration-int(0.6*baseline_duration+0.5):baseline_duration-1, :])
    strain = strain[baseline_duration:, :] - baseline_mean
    t0 = time[baseline_duration]
    time = time[baseline_duration:] - time[baseline_duration]
    return strain, time, baseline_mean, baseline_std, time[baseline_duration], t0


def cut_kymograph(strain: np.ndarray, x: np.ndarray) -> np.ndarray:
    cut_index = np.argmax(np.isfinite(strain[0, :])) + 1
    strain = strain[:, cut_index:]
    x = x[cut_index:] - x[cut_index]
    return strain, x


def saturate_kymograph(strain: np.ndarray, saturation_value: float) -> np.ndarray:
    # normalized_strain is equal to strain if strain is lower than saturation_value, and zero otherwise
    normalized_strain = strain.copy()
    normalized_strain[normalized_strain > saturation_value] = saturation_value
    return normalized_strain

def theoretical_model(
    x: np.ndarray,
    times: np.ndarray,
    D: float,
    n_modes: int,
) -> np.ndarray:
    """Dimensionless finite-length step response (amplitude equals one)."""
    length = x[-1]
    x = x[None, :]
    times = times[:, None]
    x = np.asarray(x, dtype=float)
    times = np.asarray(times, dtype=float)
    dt = times 
    x_grid, dt_grid = np.broadcast_arrays(x, dt)
    out = np.zeros(x_grid.shape, dtype=float)

    active = dt_grid > 0.0
    if not np.any(active):
        return out

    x_active = x_grid[active]
    dt_active = dt_grid[active]
    odd = 2 * np.arange(n_modes, dtype=float) + 1.0
    k = odd * np.pi / (2.0 * length)
    coefficients = 4.0 / (np.pi * odd)

    #strain computation 
    values = 1.0 - np.sum(
        coefficients[:, None]
        * np.sin(k[:, None] * x_active[None, :])
        * np.exp(-(k[:, None] ** 2) * D * dt_active[None, :]),
        axis=0,
    )
    out[active] = values
    return out

def fit_kymograph(
                    x: np.ndarray,
                    times: np.ndarray,
                    strain:  np.ndarray,
                    n_modes: int,
                    saturation_value: float
                ):

    original_shape = strain.shape
    strain = strain.flatten()
    
    def objective(log_D: float) -> float:

        D = float(np.exp(log_D))
        shape = theoretical_model(x, times, D, n_modes).flatten()
        x_flat = np.broadcast_to(x, original_shape).flatten()

        valid = (
            np.isfinite(strain)
            #& (strain < saturation_value)
            & (x_flat >= 2.0)
        )
        
        A = (
            shape[valid] @ strain[valid]
            / (shape[valid] @ shape[valid])
        )
        
        residual = strain[valid] - A * shape[valid] #element wise matrix multiplication
        return float(residual @ residual) #normal matrix multiplication 

    optimum = minimize_scalar(
        objective,
        #bracket=(np.log(0.005), np.log(0.1), np.log(1.0)),
        bounds=(np.log(0.005), np.log(1.0)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    D = float(np.exp(optimum.x))
    shape = theoretical_model(x, times, D, n_modes).flatten()
    x_flat = np.broadcast_to(x, original_shape).flatten()

    valid = (
        np.isfinite(strain)
        #& (strain < saturation_value)
        & (x_flat >= 2.0)
    )
    
    A = (
        shape[valid] @ strain[valid]
        / (shape[valid] @ shape[valid])
    )
    #print(A)

    #residual = np.zeros_like(strain)
    #residual[valid] = strain[valid] - A * shape[valid] #element wise matrix multiplication
    residual_valid = strain[valid] - A * shape[valid]
    rmse = float(np.sqrt(np.mean(residual_valid**2)))
    mae = float(np.mean(np.abs(residual_valid)))
    r_squared = float(1.0 - np.sum(residual_valid**2) / np.sum((strain[valid] - np.mean(strain[valid])) ** 2))
    stats = {
        "D": D,
        "amplitude": A,
        "rmse": rmse,
        "mae": mae,
        "r_squared": r_squared
    }
    masked_shape = np.zeros_like(strain)
    masked_shape[valid] = A * shape[valid]
    masked_shape = masked_shape.reshape(original_shape)
    residual = np.zeros_like(strain)
    residual[valid] = strain[valid] - A * shape[valid]
    strain = strain.reshape(original_shape)
    residual = residual.reshape(original_shape)
    return masked_shape, strain, residual, stats

def plot_strain(
        strain: np.ndarray, 
        x: np.ndarray, 
        time: np.ndarray,
        min: float | None = None,
        max: float | None = None
        ):
    # output the results as a heatmap
    plt.imshow(
        strain, 
        aspect='auto', 
        origin='lower', 
        cmap='viridis', 
        vmin=min,
        vmax=max,
        extent = [x[0], x[-1], time[0], time[-1]],
        )
    plt.colorbar(label='')
    plt.xticks(np.arange(0, x[-1], step=x[-1] // 4))
    plt.yticks(np.arange(0, time[-1], step=10*(time[-1] // 50)))
    plt.tick_params(axis='both', labelbottom=True, labelleft=False)

    #plt.xlabel('Position (x)')
    #plt.ylabel('Time (t)')

def plot_strain_and_signal_curve(
        x: np.ndarray,
        time: np.ndarray,
        strain: np.ndarray,
        min: float | None = None,
        max: float | None = None,
        baseline_std: float | None = None,
        amplitude: float | None = None,
        n_modes: int = 140,
        D: float | None = None
        ):
    
    y = finite_domain_signal_curve_inverse(
            x=x,
            D=D,
            threshold=baseline_std / amplitude,
            n_modes=n_modes
        )
    T1 = y[-1]
    
    plt.imshow(
        strain,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        vmin=min,
        vmax=max,
        extent=[x[0], x[-1], time[0], time[-1]]
    )
    plt.xticks(np.arange(0, x[-1], step=x[-1] // 4))
    plt.yticks(np.arange(0, time[-1], step=10*(time[-1] // 50)))
    plt.plot(x, y, color='red', linewidth=2, label='Signal Propagation Curve')
    plt.ylim([time[0], time[-1]])
    #plt.legend()
    plt.colorbar(label='')
    #plt.xlabel('Position (x)')
    #plt.ylabel('Time (t)')
    return(T1)

def plot_panel(
        saturated_strain: np.ndarray,
        theoretical_strain: np.ndarray,
        residual: np.ndarray,
        amplitude: float,
        baseline_std: float | None = None,
        D: float | None = None
        ):
# panel plot of all three heatmaps
    min = np.min([np.min(saturated_strain), np.min(theoretical_strain)])
    max = np.max([np.max(saturated_strain), np.max(theoretical_strain)])
    plt.figure(figsize=(7, 2))
    plt.subplot(1, 3, 1)
    #plt.title("$\it{in\ silico}$ Strain")
    T1 = plot_strain_and_signal_curve(
        x = x,
        time = time, 
        strain = saturated_strain,
        min=min,
        max=max,
        amplitude = amplitude,
        baseline_std = baseline_std,
        D = D
        )
    plt.subplot(1, 3, 2)
    #plt.title("Theoretical Fit")
    plot_strain(
        theoretical_strain, 
        x=x, 
        time=time,
        min=min,
        max=max
        )
    plt.subplot(1, 3, 3)
    #plt.title("Residual")
    plot_strain(
        residual, 
        x=x, 
        time=time,
        min = -0.04,
        max = 0.04
        )
    plt.subplots_adjust(wspace=0.35, bottom=0.2, top=0.9)
    plt.savefig(base_dir / f"{filename}.png", dpi=300)
    plt.show()
    return(T1)

def plot_each():
    min = np.min([np.min(saturated_strain), np.min(theoretical_strain)])
    max = np.max([np.max(saturated_strain), np.max(theoretical_strain)])
    plot_strain(
        saturated_strain, 
        x=x, 
        time=time,
        min=min,
        max=max
        )
    plt.show()
    plot_strain(
        theoretical_strain, 
        x=x, 
        time=time,
        min=min,
        max=max
        )
    plt.show()
    plot_strain(
        residual, 
        x=x, 
        time=time
        )
    plt.show()
    return

def finite_domain_signal_curve_inverse(
        x: np.ndarray,
        D: float,
        threshold: float,
        n_modes: int = 140,
    ) -> np.ndarray:

    x = np.asarray(x, dtype=float)
    length = float(x[-1])
    if length <= 0:
        raise ValueError("Domain length must be positive.")

    if D <= 0:
        raise ValueError("D must be positive.")

    if not np.isfinite(threshold):
        print("Warning: threshold is NaN or infinite. "
            "Returning NaN signal curve.")
        return np.full_like(x, np.nan, dtype=float)

    if threshold <= 0:
        # Threshold zero is reached at t = 0
        return np.zeros_like(x, dtype=float)

    if threshold >= 1:
        # The finite-domain solution approaches 1 asymptotically.
        # It does not reach 1 at finite time.
        return np.full_like(x, np.nan, dtype=float)

    xi = x / length
    odd = 2 * np.arange(n_modes, dtype=float) + 1.0
    coefficients = 4.0 / (np.pi * odd)
    # Dimensionless eigenvalues
    lambda_n = (odd * np.pi / 2.0) ** 2

    def finite_solution_dimensionless(
            xi_value: float,
            tau: float
        ) -> float:

        if tau <= 0.0:
            # At x = 0, the Dirichlet boundary is immediately 1.
            if np.isclose(xi_value, 0.0):
                return 1.0
            return 0.0

        values = (1.0 - np.sum(coefficients
                    * np.sin(odd * np.pi * xi_value / 2.0) 
                    * np.exp( -lambda_n * tau))
                )

        return float(values)

    signal_times = np.full_like(x, np.nan, dtype=float)

    for i, xi_value in enumerate(xi):

        if np.isclose(xi_value, 0.0):
            signal_times[i] = 0.0
            continue

        if xi_value < 0.0 or xi_value > 1.0:
            print(f"Warning: x = {x[i]} lies outside "
                f"the finite domain [0, {length}].")

            continue

        # ----------------------------------------------------
        # Root function
        # ----------------------------------------------------

        def root_function(tau):
            return (
                finite_solution_dimensionless(xi_value, tau) - threshold
            )

        tau_low = 0.0
        f_low = root_function(tau_low)
        if f_low >= 0.0:
            signal_times[i] = 0.0
            continue

        tau_high = 1e-8
        f_high = root_function(tau_high)
        bracket_found = False
        for _ in range(200):
            if np.isfinite(f_high) and f_high >= 0.0:
                bracket_found = True
                break
            tau_high *= 2.0
            f_high = root_function(tau_high)

        if not bracket_found:
            print(f"Warning: could not bracket threshold crossing "
                f"at x = {x[i]}.")

            print(f"    normalized threshold = {threshold}")

            print("    asymptotic solution = 1")

            continue

        try:
            tau_root = brentq(
                root_function,
                tau_low,
                tau_high,
                xtol=1e-12,
                rtol=1e-10,
                maxiter=200,
            )
            # Convert dimensionless time back to physical time
            signal_times[i] = (tau_root * length**2 / D)

        except ValueError:
            print(f"Warning: root finding failed at x = {x[i]}.")
            signal_times[i] = np.nan

    return signal_times


# =========================================================
# COMPARE STRAIN GRADIENT AT x = 0
# SEMI-INFINITE vs FINITE-DOMAIN MODEL
# =========================================================

def compare_boundary_gradients(
        time: np.ndarray,   
        D,
        amplitude,
        L,
        n_modes=140,
        t0: float = 0.0,
        baseline_std: float | None = None,
        mech_MEIDS_threshold: float | None = None,
        wound_radius: float | None = None
    ):
    """
    Compare the theoretical spatial derivative of strain at x=0
    for the semi-infinite and finite-domain models.

    Semi-infinite:
        dε/dx |_(x=0) = -A / sqrt(pi*D*t)

    Finite domain:
        dε/dx |_(x=0) =
            -(2*A/L) * sum_n exp(-D*k_n^2*t)

    where
        k_n = (2n+1)*pi/(2L)

    The absolute difference between the two gradients is calculated,
    and the first time at which this difference becomes <= threshold
    is reported.

    Time returned here is relative to the start of the kymograph
    (i.e. the time axis after baseline removal).

    """
    #threshold = 0.003  # threshold for gradient difference
    #threshold = baseline_std / amplitude  # set threshold to baseline_std / amplitude
    threshold = mech_MEIDS_threshold  

    times = time.copy()
    times[0] = 1
    # expand the times vector by appending a few more time points to ensure we capture the crossing of the threshold
    times = np.concatenate([times, np.linspace(times[-1], times[-1]*2, int(times[-1]*2-times[-1]))])
    
    gradient_semi_infinite = (
        -amplitude / np.sqrt(np.pi * D * times)
    )

    odd = 2.0 * np.arange(n_modes) + 1.0

    k = odd * np.pi / (2.0 * L)

    # Calculate all Fourier modes for all times at once
    exponent = -D * k[:, None]**2 * times[None, :]

    gradient_bounded = (
        -2.0 * amplitude / L
        * np.sum(np.exp(exponent), axis=0)
    )

    gradient_difference = np.abs(
        gradient_semi_infinite - gradient_bounded
    )
    # calculate integral of gradient_difference over time using trapezoidal rule
    
    integral_gradient_difference_on_time = cumulative_trapezoid(
        gradient_difference, 
        times, 
        initial=0.0
    ) # this is our Delta u (t), the difference in displacement between the wound edges of bounded and unbounded analytical solutions

    integral_gradient_bounded = cumulative_trapezoid(
        np.abs(gradient_bounded), 
        times, 
        initial=0.0
    ) 
    displacement_bounded = D * integral_gradient_bounded # this is our u_bounded (t), the displacement of the wound edges in the bounded analytical solution

    integral_gradient_semi_infinite = cumulative_trapezoid(
        np.abs(gradient_semi_infinite), 
        times, 
        initial=0.0
    ) 
    #print(times)
    displacement_semi_infinite = D * integral_gradient_semi_infinite # this is our u_semi_infinite (t), the displacement of the wound edges in the semi-infinite analytical solution

    # plot integrals and wound radius:
    plt.figure()
    plt.plot(times, displacement_bounded, label='Bounded Gradient Integral')
    plt.plot(times, displacement_semi_infinite, label='Semi-Infinite Gradient Integral')
    plt.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
    plt.axhline(y=wound_radius, color='g', linestyle='--', label='Wound Radius')
    plt.xlabel('Time')
    plt.ylabel('Cumulative Gradient Difference Integral')
    plt.title('Cumulative Gradient Difference vs Time')
    plt.legend()
    #plt.show()

    # inverting the integral of the bounded gradient to get the time at which the bounded gradient reaches a certain threshold
    indices_bounded = np.where(displacement_bounded >= wound_radius)[0]
    indices_semi_infinite = np.where(displacement_semi_infinite >= wound_radius)[0]
    if indices_bounded.size == 0 or indices_semi_infinite.size == 0:
        missing_models = []
        if indices_bounded.size == 0:
            missing_models.append("bounded")
        if indices_semi_infinite.size == 0:
            missing_models.append("semi-infinite")
        print(
            "Wound does not close or possible bad fit "
            f"for the {', '.join(missing_models)} model(s)."
        )
        return 
    
    first_index_bounded = indices_bounded[0]
    first_time_bounded = times[first_index_bounded]
    first_index_semi_infinite = indices_semi_infinite[0]
    first_time_semi_infinite = times[first_index_semi_infinite]

    ratio = np.abs(first_time_bounded - first_time_semi_infinite)/first_time_semi_infinite
    if ratio < threshold:
        print("MEIDS criterion satisfied: the difference in time to reach the wound radius between bounded and semi-infinite models is less than the threshold.")
        print(f"Time to reach wound radius (bounded) = {first_time_bounded:.6g}")
        print(f"Displacement of the wound edges in the bounded analytical solution = {integral_gradient_bounded[first_index_bounded]:.6g}")
        print(f"Time to reach wound radius (semi-infinite) = {first_time_semi_infinite:.6g}")
    else:
        print("MEIDS criterion NOT satisfied: the difference in time to reach the wound radius between bounded and semi-infinite models is greater than the threshold.")
        print(f"Time to reach wound radius (bounded) = {first_time_bounded:.6g}")
        print(f"Displacement of the wound edges in the bounded analytical solution = {integral_gradient_bounded[first_index_bounded]:.6g}")
        print(f"Time to reach wound radius (semi-infinite) = {first_time_semi_infinite:.6g}")

    print("--------------------------------")
    print("\nGradient difference diagnostics")
    print("--------------------------------")
    print(f"Minimum difference = {np.min(gradient_difference):.6g}")
    print(f"Maximum difference = {np.max(gradient_difference):.6g}")
    #print(f"Threshold          = {threshold:.6g}")
    print(f"Time of minimum difference = {times[np.argmin(gradient_difference)]:.6g}")
    print(f"Time of maximum difference = {times[np.argmax(gradient_difference)]:.6g}")


    return 

base_dir = Path(__file__).parent



dataset, time, x_raw, experimental_strain = load_data(base_dir / (filename + ".txt")) #

plot_strain(
    experimental_strain,
    x = x_raw,
    time = time
    )

# time after this function below is already set to start at zero at wound creation. 
experimental_strain, time, baseline_mean, baseline_std, something, t0 = remove_baseline_and_normalize(experimental_strain, time)
experimental_strain, x = cut_kymograph(experimental_strain, x_raw)
saturated_strain = saturate_kymograph(
    experimental_strain, 
    saturation_value = Config.kymograph_saturation_threshold
    )
theoretical_strain, saturated_strain, residual, stats = fit_kymograph(
    x = x, 
    times = time, 
    strain = experimental_strain, 
    n_modes = Config.n_modes, 
    saturation_value = Config.kymograph_saturation_threshold
    )

D = stats["D"]
amplitude = stats["amplitude"]
print(time[-1], "TIME -1")
calibrated_amplitude = (x_raw[-1] - x[-1])*np.sqrt(np.pi)/(2*np.sqrt(D*(time[-1])))
print(calibrated_amplitude, "calibrated amplitude")


baseline_std = 0.024 # from the baseline strain analysis in the supplemental materials
mech_MEIDS_threshold = 0.05 # threshold criterion for the mechanistic MEIDS
# baseline_std_derivative = 0.002 # from the baseline strain derivative analysis in the supplemental materials
print(x_raw[-1], x[-1])
                                   
# =========================================================
# COMPARE BOUNDARY GRADIENTS
# =========================================================

compare_boundary_gradients(
    time=time,
    D=D,
    amplitude=calibrated_amplitude,
    L=x[-1],
    n_modes=Config.n_modes,
    t0=t0,
    baseline_std=baseline_std,
    mech_MEIDS_threshold=mech_MEIDS_threshold,
    wound_radius = x_raw[-1] - x[-1]
)

print("--------------------------------")
print("Model Outputs")
print("--------------------------------")
print(baseline_std)
print(stats)

# plt.plot(signal_curve_x, time)
T1 = plot_panel(
    saturated_strain = saturated_strain,
    theoretical_strain = theoretical_strain,
    residual = residual,
    baseline_std = baseline_std,
    amplitude = stats["amplitude"],
    D = stats["D"]
)
T1 = T1 + t0

print(f'Max position = {x[-1]}, Max time (-t0) = {time[-1]}, T1 (with t0) = {T1}, t0 = {t0}, baseline_std = {baseline_std}, D = {D}')
print(f"Signal propagation time T1 (with t0) = {T1:.6g} for threshold = {baseline_std:.6g}")



    # #threshold = np.max(gradient_difference) * 0.5  # set threshold to 10% of max difference
    
    # #plot the gradient difference over time
    # plt.figure()
    # plt.plot(times, integral_gradient_difference_on_time, label='Gradient Difference Integral')
    # plt.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
    # plt.xlabel('Time')
    # plt.ylabel('Absolute Cumulative Gradient Difference Integral')
    # plt.title('Cumulative Gradient Difference vs Time')
    # plt.legend()
    # plt.show()

    # do this if using std/amplitude as threshold
    #gradient_difference = (L/amplitude) * gradient_difference  # non-dimensionalizing by amplitude and L

    # crossing = np.where(
    #     integral_gradient_difference_on_time * D >= threshold
    # )[0]

    # if len(crossing) == 0:
    #     print("--------------------------------")
    #     print("\nBoundary gradient comparison")
    #     print("--------------------------------")
    #     print(f"D = {D:.6g}")
    #     print(f"Amplitude = {amplitude:.6g}")
    #     print(f"L = {L:.6g}")
    #     print(f"Threshold = {threshold:.6g}")
    #     print(
    #         "No threshold crossing found within "
    #         f"t = [{times[0]:.6g}, {times[-1]:.6g}]"
    #     )

    #     return np.nan, threshold


    # i = crossing[0]
    # threshold_time = times[i]


    # gradient_si_at_threshold = (
    #     -amplitude
    #     / np.sqrt(np.pi * D * threshold_time)
    # )

    # gradient_bounded_at_threshold = (
    #     -2.0 * amplitude / L
    #     * np.sum(
    #         np.exp(
    #             -D * k**2 * threshold_time
    #         )
    #     )
    # )

    # actual_difference = abs(
    #     gradient_si_at_threshold
    #     - gradient_bounded_at_threshold
    # )

    # print("--------------------------------")
    # print("\nBoundary gradient comparison")
    # print("--------------------------------")
    # print(f"D = {D:.6g}")
    # print(f"Amplitude = {amplitude:.6g}")
    # print(f"L = {L:.6g}")
    # print(f"Threshold = {threshold:.6g}")
    # print()
    # print(
    #     "Semi-infinite gradient at x=0 = "
    #     f"{gradient_si_at_threshold:.6g}"
    # )
    # print(
    #     "Bounded gradient at x=0        = "
    #     f"{gradient_bounded_at_threshold:.6g}"
    # )
    # print(
    #     "Absolute difference             = "
    #     f"{actual_difference:.6g}"
    # )
    # print()
    # print(
    #     "First time where difference <= "
    #     f"{threshold}: t = {threshold_time:.6g}"
    # )