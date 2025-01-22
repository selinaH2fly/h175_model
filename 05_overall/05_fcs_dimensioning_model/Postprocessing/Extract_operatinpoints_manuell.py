# -*- coding: utf-8 -*-
"""
Created on Tue Dec 17 10:09:23 2024

@author: wenzel.gassner
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# 1. Load CSV
def load_data(file_path):
    """Load the CSV file into a Pandas DataFrame."""
    try:
        data = pd.read_csv(file_path)
        data = data[(data["eol (t/f)"] == False) & (data["converged (t/f)"] == True)]
        return data
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

# 2. Combined Polynomial Fitting and Evaluation
def fit_custom_polynomial(x, y, degrees):
    """
    Fit a custom polynomial using specified degrees.
    
    Parameters:
    - x: Input feature values.
    - y: Target values.
    - degrees: List of specific powers to use in the polynomial.
    
    Returns:
    - coeffs: Coefficients of the fitted polynomial.
    - r2: R² value of the fit.
    - poly_eq: Function to calculate the combined polynomial.
    """
    # Create the design matrix based on specified degrees
    X_design = np.column_stack([x**d for d in degrees])
    coeffs = np.linalg.lstsq(X_design, y, rcond=None)[0]  # Fit coefficients
    y_pred = X_design @ coeffs  # Predicted values
    r2 = r2_score(y, y_pred)  # Compute R²
    
    # Define the custom polynomial equation
    def poly_eq(input_x):
        return sum(c * (input_x**d) for c, d in zip(coeffs, degrees))
    
    return coeffs, r2, poly_eq

# 3. Plotting
def plot_custom_fit(x, y, poly_eq, degrees, coeffs, r2, column_name, exclude_data,ylimit):
    """
    Plot the data points and custom polynomial fit.
    
    Parameters:
    - x: Input feature values.
    - y: Target values.
    - poly_eq: Function representing the custom polynomial fit.
    - degrees: Degrees used in the polynomial.
    - coeffs: Coefficients of the fit.
    - r2: R² value of the fit.
    - column_name: Name of the observed column.
    """
    plt.figure(figsize=(10, 6))
    if exclude_data:
        plt.scatter(x, y, label="Data Points", color="gray", alpha=0.1)
    else:
        plt.scatter(x, y, label="Data Points", color="gray")
    x_sorted = np.sort(x)
    plt.plot(x_sorted, poly_eq(x_sorted), label=f"Custom Fit\nDegrees: {degrees}\n"
                                                f"Coefficients: {coeffs}\nR²: {r2:.3f}", color="red")
    plt.title(f"{column_name} vs Current (Custom Polynomial Fit)")
    plt.xlabel("Current (A)")
    plt.ylabel(column_name)
    plt.legend(loc="best", fontsize=10)
    plt.ylim(ylimit)
    plt.grid(True)
    plt.show()

# 4. Main Function
def main_observe(file_path, column_to_observe, degrees, exclude_data,slider,ylimit):
    """
    Main function to observe a specific column and apply a custom polynomial fit.
    
    Parameters:
    - file_path: Path to the CSV file.
    - column_to_observe: The column to observe and fit.
    - degrees: List of degrees to include in the custom polynomial fit.
    """
    # Load data
    data = load_data(file_path)
    if data is None:
        return
    
    # Check if column exists
    if column_to_observe not in data.columns:
        print(f"Column '{column_to_observe}' not found in the data.")
        return
    
    # Extract data for the specified column
    xx = data['current_A (Value)'].dropna()
    x = xx[(xx >= slider[0]) & (xx <= slider[1])]
    yy = data[column_to_observe].dropna()
    y = yy[(xx >= slider[0]) & (xx <= slider[1])]
    x, y = x.align(y, join="inner")  # Align indices
    
    # Fit custom polynomial and plot
    coeffs, r2, poly_eq = fit_custom_polynomial(x, y, degrees)
    print(f"Fitted Coefficients for {column_to_observe}: {coeffs}")
    print(f"R² Value for {column_to_observe}: {r2:.3f}")
    
    plot_custom_fit(x, y, poly_eq, degrees, coeffs, r2, column_to_observe, exclude_data,ylimit)

# 5. Execution
if __name__ == "__main__":
    file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_0-0ft__1\optimized_parameters_10-154kW_455-455_0-0ft.csv"
    column_to_observe = "cathode_pressure_drop_bar"
    degrees = [0,1]  # List of polynomial terms to combine
    exclude_data = False
    slider = [450,600]
    ylimit = [0,0.3]
    main_observe(file_path, column_to_observe, degrees, exclude_data,slider,ylimit)


# "cathode_rh_in_perc (Value)": 2,#?FFT
# "stoich_cathode (Value)": 2,# ab 100 A const 1.6
# "pressure_cathode_in_bara (Value)": 3,#
# "temp_coolant_inlet_degC (Value)": 0,#
# "temp_coolant_outlet_degC (Value)": 1,#
# "stoich_anode (Value)": 2,#oder 3
# "pressure_anode_in_bara (Value)": 3,#
##cathode_pressure_drop_bar