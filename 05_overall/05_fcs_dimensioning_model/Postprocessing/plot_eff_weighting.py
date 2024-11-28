# %% Imports:
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from get_plot_settings import *


# %% PLOT: system efficiency (aka Flade plot)
def plot_eff_vs_weighting(plot_params, params_general, show_plot, saving=True):
    """
    Plot of system power vs (system power/hydrogen sonsumption) with polynomial fit.
    aka. Flade Plot.
    
    - data : List of DataFrames for different cellcounts.
    - titles: List of strings, corresponding to the titles for each dataset.
    - colors: List of strings, corresponding to the colors used inside of th eplot to distinglish different cellcounts.
    - fl_set: Int [0, 150] kft, specific FL at which the plot will be generated.
    - saving: Boolean, if True, saves the plots as PNG files.
    """
    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings'] 
    titles = params_general['titles']
    colors = params_general['colors']
    markers = params_general['markers_oL']
    power_constraint = params_general['power_constraint']

    # Store handles and labels for manual legend creation
    handles = []
    labels = []
    for power_constraint, fl in itertools.product(power_constraint, fl_set):     
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.tight_layout()
        for df, title, color in zip(data, titles, colors):
            df = filter_data_by_fl_and_power_constraint(df, fl, power_constraint)
            if df.empty:
                print(f"No data available for System Efficiency vs Weighting Factor {title} at FL {fl} or for Power Constraint{power_constraint}. Skipping plot.")
                continue  # Skip plotting if no data exists   
            for filter_eol, linestyle, marker, label_suffix in [(False, '-', markers[0], 'BoL'), (True, '--', markers[1], 'EoL')]:
                # Apply the filter based on the function argument
                filtered_df = df[(df["eol (t/f)"] == filter_eol) 
                                &(df["current_A (Value)"] <= 700)]
                if filtered_df.empty:
                    print(f'System Efficiency vs weighting plot: no data for Filter EoL=={filter_eol} or no data with current below 700A available')
                else:
                    # Scatter plot for each dataset TODO: magic 33.3 to plot_params
                    scatter = ax.scatter(filtered_df['weighting ([0,1])'], 
                                        (filtered_df['System Power (kW)']/ (filtered_df['Hydrogen Supply Rate (g/s)']* 33.33 * 3600))*1000, 
                                        s=100, edgecolor='k', color=color, marker=marker)
                    
                    # Extract x and y data
                    x = filtered_df['weighting ([0,1])']
                    y = (filtered_df['System Power (kW)'] / (filtered_df['Hydrogen Supply Rate (g/s)']* 33.33 * 3600))*1000
                    
                    # Construct the design matrix [x^2, x, 1]
                    A = np.vstack([x**2, x**1, x**0]).T
                    
                    # Perform least squares fitting
                    coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
                    
                    line = create_plot_polynomial_function(ax, x, linestyle, color, coeffs)

                    
                    # Add the polynomial formula to the legend
                    formula = f'{title} ({label_suffix}) Fit: {coeffs[0]:.2e}x² + {coeffs[1]:.2e}x + {coeffs[2]:.2e}'
                    
                    
                    # Collect handles and labels for the legend
                    handles_lables_for_legends(handles, labels, scatter, title, label_suffix, line, formula)

        # Create the legend
        ax.legend(handles, labels, loc='best')
        handles.clear()
        labels.clear()
        # Set title and axis labels
        plot_params.update({'title': f'Efficiency vs Weighting Factor, FL {fl}, Power Constraint {power_constraint}'})
        configure_axes(ax, **plot_params)
        
        if saving and ax.collections:
            file_path = create_plot_save_directory(f'Efficiency_vs_Weighting_Factor_FL_{fl}_Power_Constraint_{power_constraint}.png', None, fl)
            plt.savefig(file_path, bbox_inches='tight')      
        plt.show() if show_plot and ax.collections else plt.close()
