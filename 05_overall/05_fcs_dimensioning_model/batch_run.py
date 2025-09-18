import time
import subprocess
import itertools
from collect_data import consolidate_experiment_data
from Postprocessing.get_plots import analyze_data
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

class SimulationSetup:
    def __init__(self):
        #Enter a good name for the simulation:
        self.dir_prefix = "00_NMi_test_run"
        #Simulation parameters:
        self.param_grid = {
            "power":        [50,60,70,80,90,100,110,120,130,140,150,160]*5,
            "cellcount":    [298],
            "modulecount":  [1],
            "flightlevel":  [0],
            #!! CHANGE simulation bounds & Cellcount when changing Stacks!
            "stack":        ["NMI"],#["p10_fully_informed", "NMI", "LT", "HT"]
            "ktas":         [100],
            "rad":          ["None"],
            "map":          ["None"],#["None", "VSEC15","Iris","Scalable", "MPC"]
            "eol":          [False],
            "weighting":    [0]
        }
        self.saving = True
        self.cores = 25

    def get_parameter_combinations(self):
        """ Generates all combinations of parameters from the parameter grid dict."""
        keys, values = zip(*self.param_grid.items())
        for combination in itertools.product(*values):
            yield dict(zip(keys, combination))

def save_failed_case(parameter, error_message):
    with open("failed_cases.txt", "a") as file:
        file.write(f"Parameter: {parameter}, Error: {error_message}\n")

def build_command(parameter):
    command = [
        "python", "model_run.py",
        "--power", str(parameter["power"]),
        "--cellcount", str(parameter["cellcount"]),
        "--modulecount", str(parameter["modulecount"]),
        "--flightlevel", str(parameter["flightlevel"]),
        "--stack", str(parameter["stack"]),
        "--ktas", str(parameter["ktas"]),
        "--rad", str(parameter["rad"]),
        "--map", str(parameter["map"]),
        "--eol", str(parameter["eol"]),
        "--weighting", str(parameter["weighting"])
    ]
    return command

def run_subprocess(parameter):
    command = build_command(parameter)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        save_failed_case(parameter, result.stderr)
        return (False, parameter, result.stderr)
    return (True, parameter, result.stdout)

def print_time(time1, time2):
    dt = (time2 - time1)
    print("#######   time elapsed for batch run   #######")
    print(f'#######   {dt:.2f} s   #######')
    print(f'#######   {dt/60:.2f} min #######')
    print(f'#######   {dt/60/60:.2f} h #######')

def main():
    time_start = time.time()
    setup = SimulationSetup()
    parameters = list(setup.get_parameter_combinations())
    max_workers = min(setup.cores, len(parameters))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_subprocess, param): param for param in parameters}
        time.sleep(1)
        for future in tqdm(as_completed(futures), total=len(futures), desc="Optimization Progress"):
            success, param, output = future.result()
            if success:
                print(f"Success for parameter {param}: {output}")
            else:
                print(f"Failed for parameter {param}: {output}")

    print("Done with batch run... Gathering data and starting plotting...")
    path_to_data = consolidate_experiment_data(setup.dir_prefix)
    time_end = time.time()
    print_time(time_start, time_end)
    analyze_data(_file_path1=path_to_data, saving=setup.saving)

if __name__ == '__main__':
    main()