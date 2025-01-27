import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import csv
from sklearn.metrics import r2_score
import re

# 1. Load CSV
def load_data(file_path):
    """Load the CSV file into a Pandas DataFrame."""
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

# 2. Polynomial Fitting and Evaluation
def fit_polynomial(x, y, degree):
    """Fit a polynomial and return coefficients and R² value."""
    coeffs = np.polyfit(x, y, degree)
    poly_eq = np.poly1d(coeffs)
    y_pred = poly_eq(x)
    r2 = r2_score(y, y_pred)
    return coeffs, r2, poly_eq

# 3. Plotting
def plot_with_fit(x, y, poly_eq, degree, r2, column_name, output_dir):
    """Plot data points and polynomial fit and save the plot."""
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, label="Data Points", color="blue")
    x_sorted = np.sort(x)
    plt.plot(x_sorted, poly_eq(x_sorted), label=f"{degree}-degree fit", color="red")
    plt.title(f"{column_name} vs Current")
    plt.xlabel("Current (A)")
    plt.ylabel(column_name)
    plt.legend()
    plt.annotate(f"Degree: {degree}\nR²: {r2:.3f}\nCoefficients: {poly_eq}", 
                 xy=(0.05, 0.95), xycoords="axes fraction", fontsize=10, 
                 backgroundcolor="white", verticalalignment="top")
    plt.grid(True)
    #plt.show()
    # Save the plot
    # Sanitize column name for filename
    sanitized_column_name = re.sub(r'[<>:"/\\|?*]', '_', column_name)
    plot_file = os.path.join(output_dir, f"{sanitized_column_name}_fit_plot.png")
    plt.savefig(plot_file, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {plot_file}")
    plt.show()

# 4. Save All Fits to CSV
def save_all_fits_to_csv(results, output_file):
    """
    Save polynomial fits for all degrees and columns into a CSV file.
    
    Parameters:
    - results: List of dictionaries containing all fit results.
    - output_file: Path to the output CSV file.
    """
    headers = ["Column", "Degree", "Coefficients", "R²"]
    try:
        with open(output_file, mode='w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            writer.writerows(results)
        print(f"Fit results saved to {output_file}")
    except Exception as e:
        print(f"Error writing results to CSV: {e}")

# 5. Main Function with User-Selected Fits
def main_with_selected_fits(file_path, selected_fits, degrees_to_fit, output_dir):
    """
    Main function with user-selected fits for final evaluation.
    
    Parameters:
    - file_path: Path to the CSV file.
    - selected_fits: Dictionary with column names as keys and the degree of fit as values.
    - degrees_to_fit: List of degrees to fit initially.
    - output_dir: Directory to save the plots and results.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    data = load_data(file_path)
    if data is None:
        return
    
    # Filter data
    data = data[(data["eol (t/f)"] == False)]
    
    # Initialize a list to store all fit results
    all_fit_results = []
    
    for column in selected_fits.keys():
        if column not in data.columns:
            print(f"Column {column} not found in data.")
            continue
        
        # Extract x and y
        x = data['current_A (Value)'].dropna()
        y = data[column].dropna()
        x, y = x.align(y, join="inner")
        
        # Fit and store results for all degrees
        for degree in degrees_to_fit:
            coeffs, r2, poly_eq = fit_polynomial(x, y, degree)
            all_fit_results.append({
                "Column": column,
                "Degree": degree,
                "Coefficients": ', '.join(map(str, coeffs)),
                "R²": r2
            })
        
        # Plot the selected degree
        selected_degree = selected_fits[column]
        coeffs, r2, poly_eq = fit_polynomial(x, y, selected_degree)
        plot_with_fit(x, y, poly_eq, selected_degree, r2, column, output_dir)
    
    # Save all fits to CSV
    output_csv = os.path.join(output_dir, "fit_results.csv")
    save_all_fits_to_csv(all_fit_results, output_csv)

# 6. Execution
if __name__ == "__main__":
    output_dir = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_0-0ft__1\00_Plots"
    degrees_to_fit = [0, 1, 2, 3]  # Degrees to evaluate initially
    file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_0-0ft__1\optimized_parameters_10-154kW_455-455_0-0ft.csv"

    # User-selected fits for final evaluation
    selected_fits = {
        #"Cell Voltage (V)": 3,
        #"System Power (kW)": 2,
        "cathode_rh_in_perc (Value)": 2,
        "stoich_cathode (Value)": 2,
        "pressure_cathode_in_bara (Value)": 3,
        "temp_coolant_inlet_degC (Value)": 0,
        "temp_coolant_outlet_degC (Value)": 1,
        "stoich_anode (Value)": 2,
        "pressure_anode_in_bara (Value)": 3,
        "Hydrogen Supply Rate (g/s)": 1,
        "cathode_pressure_drop_bar": 1,
        "anode_pressure_drop_bar": 1,
        #"hydrogen_supply_by_lambda": 1,
        "thermal_pressure_drop_bar": 1
    }

    main_with_selected_fits(file_path, selected_fits, degrees_to_fit, output_dir)