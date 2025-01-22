# -*- coding: utf-8 -*-
"""
Created on Tue Dec 17 10:09:44 2024

@author: wenzel.gassner
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

name = "cathode_pressure_drop"
def piecewise_function(x):
    # First condition: 0 <= x <= 430
    if 0 <= x <= 600:
        return  0.0004*x


# Generate current values from 0 to 600 A, in steps of 25
currents = np.arange(0, 601, 25)

# Set the desired number of decimal places for rounding
decimal_places =2  # You can change this value as needed

# Evaluate the function for each current value and round the results
values = np.array([round(piecewise_function(c), decimal_places) for c in currents])

# Create a pandas DataFrame to display the table
table = pd.DataFrame({'Current (A)': currents, f'{name}': values})

# Save the table as a CSV file
table.to_csv(f'Clear_fit_{name}.csv', index=False)
print(table.to_string(index=False))

# Plot the function
plt.figure(figsize=(10, 6))
plt.plot(currents, values, marker='o', label='Piecewise Function', color='b')
#plt.vlines(160,1.5, 3.0, color="k", alpha=0.5)
plt.ylim([0,0.3])

plt.title(f'{name} vs Current')
plt.xlabel('Current (A)')
plt.ylabel(f'{name}')
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save the plot as an image file
plt.savefig(f'Clear_fit_{name}.png')

# Show the plot
plt.show()