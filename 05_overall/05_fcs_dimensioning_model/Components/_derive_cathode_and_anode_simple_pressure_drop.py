import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


current_A_arr = np.array([0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810])
dp_anode_mbar_arr = np.array([44,44,56,74,86,105,107,111,108,110,113,118,121,126,132,133,147,188,194,200,200])
dp_cathode_mbar_arr = np.array([71,71,97,122,145,170,202,265,326,375,405,429,447,458,460,463,456,441,447,456,456])


def interpolate_dp_anode_bar(I_A: float) -> float:
	"""
	Interpolate anode pressure drop Δp in [bar] for a single current I_A [A].
	Keeps the original data in a pandas DataFrame within the function.
	Values outside the data range are clipped to endpoints.
	"""
	# Original data from EKPO Excel 15.08.25
	df = pd.DataFrame({
		"current_A": [0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810],
		"dp_mbar":   [44,44,56,74,86,105,107,111,108,110,113,118,121,126,132,133,147,188,194,200,200],
	})
	I_A_val = float(I_A)
	dp_mbar_val = float(np.interp(I_A_val, df["current_A"].to_numpy(), df["dp_mbar"].to_numpy()))
	dp_bar_val = dp_mbar_val * 1e-3
	return dp_bar_val


def interpolate_dp_cathode_bar(I_A: float) -> float:
	"""
	Interpolate cathode pressure drop Δp in [bar] for a single current I_A [A].
	Keeps the original data in a pandas DataFrame within the function.
	Values outside the data range are clipped to endpoints.
	"""
	# Original data from EKPO Excel 15.08.25
	df = pd.DataFrame({
		"current_A": [0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810],
		"dp_mbar":   [71,71,97,122,145,170,202,265,326,375,405,429,447,458,460,463,456,441,447,456,456],
	})
	I_A_val = float(I_A)
	dp_mbar_val = float(np.interp(I_A_val, df["current_A"].to_numpy(), df["dp_mbar"].to_numpy()))
	dp_bar_val = dp_mbar_val * 1e-3
	return dp_bar_val


def plot_pressure_drops_vs_current(ax, I_A, dp_anode_mbar, dp_cathode_mbar, title_suffix: str = ""):
	"""
	Plot dp_anode and dp_cathode vs current on a provided Axes.
	Returns the Axes for chaining. Use this with an existing Figure/Axes.
	"""
	I_A = np.asarray(I_A, dtype=float)
	dp_anode_mbar = np.asarray(dp_anode_mbar, dtype=float)
	dp_cathode_mbar = np.asarray(dp_cathode_mbar, dtype=float)

	ax.plot(I_A, dp_anode_mbar, marker="o", lw=1.5, label="anode Δp [mbar]")
	ax.plot(I_A, dp_cathode_mbar, marker="s", lw=1.5, label="cathode Δp [mbar]")
	ax.set_xlabel("Current I [A]")
	ax.set_ylabel("Pressure drop Δp [mbar]")
	ax.grid(True, ls=":")
	ax.legend()
	if title_suffix:
		ax.set_title(f"Anode/Cathode pressure drops vs I {title_suffix}")
	else:
		ax.set_title("Anode/Cathode pressure drops vs I")
	return ax


if __name__ == "__main__":
	fig, ax = plt.subplots(figsize=(7.0, 4.5))
	plot_pressure_drops_vs_current(ax, current_A_arr, dp_anode_mbar_arr, dp_cathode_mbar_arr)
	plt.tight_layout()
	plt.show()

