import os
import shutil
import pandas as pd

def consolidate_experiment_data(dir_prefix, working_directory=None):
    """
    Collects all *_gpr_doe_model_optimization_experiment folders, moves them into a new directory,
    and consolidates their CSVs into one file.

    Parameters
    ----------
    dir_prefix : str
        Prefix for the new directory and consolidated CSV.
    working_directory : str or None
        Directory to search in. Defaults to current working directory.

    Returns
    -------
    str
        Path to the consolidated CSV file.
    """
    if working_directory is None:
        working_directory = os.getcwd()

    # Find a unique directory name
    experimentID = 1
    while True:
        new_dir = os.path.join(working_directory, f"{dir_prefix}_consolidated_{experimentID}")
        if not os.path.exists(new_dir):
            os.makedirs(new_dir)
            break
        experimentID += 1

    # Find all experiment directories
    experiment_dirs = [
        d for d in os.listdir(working_directory)
        if os.path.isdir(os.path.join(working_directory, d)) and d.endswith('_gpr_doe_model_optimization_experiment')
    ]

    data_frames = []
    columns = None

    for experiment_dir in experiment_dirs:
        src_path = os.path.join(working_directory, experiment_dir)
        dst_path = os.path.join(new_dir, experiment_dir)
        shutil.move(src_path, dst_path)

        csv_path = os.path.join(dst_path, 'optimized_input_data.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if columns is None:
                columns = df.columns
            data_frames.append(df)

    if data_frames:
        consolidated_df = pd.concat(data_frames, ignore_index=True)
        consolidated_csv_path = os.path.join(new_dir, f"{dir_prefix}_optimized_parameters.csv")
        consolidated_df.to_csv(consolidated_csv_path, index=False, header=True)
        print(f"Consolidated CSV created at {consolidated_csv_path}")
        return consolidated_csv_path
    else:
        print("No CSV files found to consolidate.")
        return None