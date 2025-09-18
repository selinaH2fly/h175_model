import numpy as np
import matplotlib.pyplot as plt
import os, sys

# Ensure repository root is on sys.path so we can import Components and parameters
THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Components.stack import Stack
from parameters import Stack_Parameters

# 0) Load NMI stack configuration (we will estimate cooling coefficients here)
stack_params = Stack_Parameters("NMI")

# 1) Input data (units encoded in variable names; companion *_unit strings provided)
current_A_arr       = np.array([0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810])         # [A]
cell_voltage_V_arr  = np.array([0.853,0.853,0.825,0.803,0.785,0.770,0.758,0.737,0.717,0.699,0.686,0.674,0.663,0.657,0.653,0.650,0.647,0.643,0.639,0.637,0.637])      # [V]
T_in_degC_arr       = np.array([60.6, 60.6, 62.4, 63.9, 65.1, 65.9, 66.5, 67.0, 67.4, 67.7, 68.1, 68.5, 69.0, 69.4, 69.6, 69.8, 70.1, 70.3, 70.6, 70.9, 70.9])       # [degC]
dT_degC_arr         = np.array([1.0, 1.0, 2.4, 3.9, 4.9, 5.7, 6.0, 6.5, 6.9, 7.4, 7.9, 8.6, 9.6, 10.6, 11.1, 11.6, 12.2, 12.7, 13.4, 14.0, 14.0])                  # [degC]
dp_bar_arr          = np.array([0.153,0.153,0.131,0.120,0.133,0.154,0.187,0.261,0.339,0.427,0.510,0.577,0.652,0.679,0.699,0.706,0.753,0.870,0.856,0.845,0.845])      # [bar]
dp_mbar_arr         = dp_bar_arr * 1000.0                                                                                                                          # [mbar]
T_out_degC_arr      = T_in_degC_arr + dT_degC_arr                                                                                                                   # [degC]
ambient_pressure_Pa = 1.01325e5                                                                                                                                      # [Pa]


# Cell count from Stack_Parameters (NMI)
cellcount_arr = np.full(current_A_arr.shape, stack_params.cell_count, dtype=int)



# 2) Compute volumetric flow using Stack
Vdot_m3_s_arr = []  # [m^3/s]
for cellcount, I, U, TinC, ToutC in zip(cellcount_arr, current_A_arr, cell_voltage_V_arr, T_in_degC_arr, T_out_degC_arr):
    # Use NMI cellcount; coefficients set to zero because we are estimating them from data
    st = Stack(cellcount=cellcount, cooling_pressure_drop_coefficients=[0.0, 0.0, 0.0], stack_model=stack_params.stack_model)
    st.current_A = I
    st.cell_voltage_V = U
    st.temp_coolant_in_K  = TinC + 273.15   # [K]
    st.temp_coolant_out_K = ToutC + 273.15  # [K]
    flow_m3_s = st.calculate_coolant_flow(ambient_pressure_Pa)
    Vdot_m3_s_arr.append(flow_m3_s)
Vdot_m3_s_arr = np.asarray(Vdot_m3_s_arr, dtype=float)

# 3) Fit polynomial dp = a*Q^2 + b*Q (+ d*Q^3) with Q in L/min and dp in mbar
def to_L_per_min(flow_m3_s: np.ndarray) -> np.ndarray:
    """Convert volumetric flow from [m^3/s] to [L/min]."""
    return np.asarray(flow_m3_s) * 1000.0 * 60.0


def poly_fit_with_metrics(x: np.ndarray, y: np.ndarray, deg: int):
    # Fit polynomial of given degree, return coeffs (highest->lowest), predictions, and metrics
    coeffs = np.polyfit(x, y, deg)
    y_pred = np.polyval(coeffs, x)
    resid = y - y_pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y))**2)) if len(y) > 1 else 0.0
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(ss_res / max(len(y) - (deg + 1), 1)))
    return coeffs, y_pred, r2, rmse, resid


def poly_fit_through_origin_with_metrics(Q_L_min: np.ndarray, dp_mbar: np.ndarray, deg: int):
    """
    Least-squares fit with intercept fixed at 0.
    deg=2: dp = a*Q^2 + b*Q
    deg=3: dp = d*Q^3 + a*Q^2 + b*Q
    Returns: coeffs (highest->lowest, with trailing 0 intercept), predictions, R^2, RMSE, residuals
    """
    Q = np.asarray(Q_L_min, dtype=float)
    y = np.asarray(dp_mbar, dtype=float)
    if deg == 2:
        X = np.column_stack([Q**2, Q])
    elif deg == 3:
        X = np.column_stack([Q**3, Q**2, Q])
    else:
        raise ValueError("deg must be 2 or 3 for through-origin fit")

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    resid = y - y_pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y))**2)) if len(y) > 1 else 0.0
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    dof = max(len(y) - X.shape[1], 1)
    rmse = float(np.sqrt(ss_res / dof))

    # Build coeffs for np.polyval (highest->lowest), append 0 for intercept
    if deg == 2:
        a2, b1 = beta
        coeffs = np.array([a2, b1, 0.0])
    else:
        d3, a2, b1 = beta
        coeffs = np.array([d3, a2, b1, 0.0])

    return coeffs, y_pred, r2, rmse, resid


def plot_fit(x_Q, y_dp, coeffs_list, labels, title_suffix=""):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax, axr = axes

    # Scatter data
    ax.scatter(x_Q, y_dp, color="k", s=25, label="data")

    # Plot each fit
    x_grid = np.linspace(0, max(x_Q) * 1.05, 300)
    for coeffs, label in zip(coeffs_list, labels):
        y_grid = np.polyval(coeffs, x_grid)
        ax.plot(x_grid, y_grid, lw=2, label=label)

    ax.set_ylabel("Pressure drop Δp [mbar]")
    ax.grid(True, ls=":" )
    ax.legend()

    # Residuals for the last fit in list
    y_hat_last = np.polyval(coeffs_list[-1], x_Q)
    residuals = y_dp - y_hat_last
    axr.axhline(0, color="k", lw=1)
    axr.scatter(x_Q, residuals, color="#1f77b4", s=20)
    axr.set_xlabel("Coolant flow Q [L/min]")
    axr.set_ylabel("residual = measured − predicted [mbar]")
    axr.grid(True, ls=":" )
    fig.suptitle(f"Cooling pressure drop fits{title_suffix}")
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    return fig, axes


def plot_data_vs_stack_model(Q_L_min: np.ndarray, dp_mbar: np.ndarray, stack_params: Stack_Parameters, title_suffix: str = ""):
    """
    Plot measured Δp vs Q together with predictions from Stack.calculate_pressure_drop_cooling
    using the coefficients currently set in parameters for the active stack model.
    """
    # Convert Q [L/min] to m^3/s for Stack
    Q_m3_s = np.asarray(Q_L_min, dtype=float) / (1000.0 * 60.0)

    # Predict using Stack.calculate_pressure_drop_cooling (returns Pa)
    coeffs = stack_params.cooling_pressure_drop_coefficients
    dp_pred_mbar = []
    st = Stack(cellcount=stack_params.cell_count, cooling_pressure_drop_coefficients=coeffs, stack_model=stack_params.stack_model)
    for q in Q_m3_s:
        st.coolant_flow_m3_s = float(q)
        dp_pa = st.calculate_pressure_drop_cooling()
        dp_pred_mbar.append(dp_pa / 100.0)  # 1 mbar = 100 Pa
    dp_pred_mbar = np.asarray(dp_pred_mbar)

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(Q_L_min, dp_mbar, s=25, c="k", label="measured data")
    # Sort for a nice line plot
    order = np.argsort(Q_L_min)
    ax.plot(np.asarray(Q_L_min)[order], dp_pred_mbar[order], lw=2, label="Stack.calculate_pressure_drop_cooling")
    ax.set_xlabel("Coolant flow Q [L/min]")
    ax.set_ylabel("Pressure drop Δp [mbar]")
    ax.grid(True, ls=":")
    ax.legend()
    fig.suptitle(f"Measured vs. Stack cooling Δp{title_suffix}")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig, ax


def main(degree: int = 2, save_fig: bool = False, fig_path: str = "cooling_dp_fit.png"):
    # Prepare data in desired units
    Q_L_min_arr = to_L_per_min(Vdot_m3_s_arr)     # [L/min]
    Q_L_min_arr_unit = "L/min"
    dp_data_mbar_arr = dp_mbar_arr.astype(float)  # [mbar]

    # Guard against negatives or NaNs
    mask = np.isfinite(Q_L_min_arr) & np.isfinite(dp_data_mbar_arr)
    Q = Q_L_min_arr[mask]
    dp = dp_data_mbar_arr[mask]

    # Fit selected degree
    degree = int(degree)
    if degree not in (2, 3):
        print(f"Unsupported degree={degree}; falling back to quadratic (2).")
        degree = 2

    coeffs, y_pred, r2, rmse, resid = poly_fit_through_origin_with_metrics(Q, dp, degree)

    # Also compute quadratic for comparison if cubic requested
    coeffs_list = [coeffs]
    labels = [f"deg {degree} (through 0): R²={r2:.4f}, RMSE={rmse:.2f} mbar"]
    coeffs2 = None
    if degree == 3:
        coeffs2, _, r2_2, rmse_2, _ = poly_fit_through_origin_with_metrics(Q, dp, 2)
        coeffs_list = [coeffs2, coeffs]
        labels = [f"deg 2 (through 0): R²={r2_2:.4f}, RMSE={rmse_2:.2f} mbar",
                  f"deg 3 (through 0): R²={r2:.4f}, RMSE={rmse:.2f} mbar"]

    # Report coefficients for Stack model (expects dp[mbar] = a*Q^2 + b*Q + c with Q in L/min)
    # If cubic requested, map the quadratic fit to the Stack (the Stack supports up to quadratic today).
    coeffs_for_stack = coeffs if degree == 2 else coeffs2
    # Through-origin mapping: c0 = 0
    if coeffs_for_stack is None:
        raise RuntimeError("Quadratic coefficients unavailable for Stack mapping")
    a2, b1 = coeffs_for_stack[0], coeffs_for_stack[1]
    c0 = 0.0

    print("\nEstimated cooling pressure drop coefficients for Stack (units: mbar, Q in L/min):")
    print(f"  a2 (Q^2): {a2:.6g}")
    print(f"  b1 (Q^1): {b1:.6g}")
    print(f"  c0 (Q^0): {c0:.6g}")
    print("\nThese map directly to parameters.py -> Stack_Parameters(...)[\"cooling_pressure_drop_coefficients\"]")
    if degree == 3:
        d3, a2c, b1c, _ = coeffs  # cubic through origin (c0 fixed to 0)
        print("\nCubic fit (through 0, not used in Stack yet):")
        print(f"  d3 (Q^3): {d3:.6g}")
        print(f"  a2 (Q^2): {a2c:.6g}")
        print(f"  b1 (Q^1): {b1c:.6g}")

    # Plot
    fig, _ = plot_fit(Q, dp, coeffs_list, labels, title_suffix=f" (degree {degree})")
    if save_fig:
        try:
            fig.savefig(fig_path, dpi=160)
            print(f"Saved figure to {fig_path}")
        except Exception as e:
            print(f"Could not save figure: {e}")
    plt.show()

    # Separate figure: measured vs. Stack.calculate_pressure_drop_cooling
    fig2, _ = plot_data_vs_stack_model(Q, dp, stack_params, title_suffix=f" ({stack_params.stack_model})")
    if save_fig:
        try:
            fig2.savefig("cooling_dp_measured_vs_stack.png", dpi=160)
            print("Saved figure to cooling_dp_measured_vs_stack.png")
        except Exception as e:
            print(f"Could not save figure: {e}")
    plt.show()


if __name__ == "__main__":
    # Change degree to 3 to compare cubic vs. quadratic
    main(degree=2, save_fig=False)
