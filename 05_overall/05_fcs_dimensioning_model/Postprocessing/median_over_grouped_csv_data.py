import pandas as pd

# Load the CSV file
input_file = r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\optimized_parameters_40-60kW_455-455_80-100ft.csv"  # Replace with your input file name
output_file = r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\optimized_parameters_40-60kW_455-455_80-100ft_median_3.csv"  # Replace with your desired output file name

# Read the CSV into a DataFrame
df = pd.read_csv(input_file)

# Group by columns X, Y, Z and calculate the median for each group, further round all for the second digits

grouped = df.groupby(["Power Constraint (kW)", "Specified Cell Count", "Flight Level (100x ft)"]).median().reset_index()
grouped = grouped.round(2)

# Save the resulting DataFrame to a new CSV file
grouped.to_csv(output_file, index=False)