""" plot generation for the operating map of recirculation pump  at Idle, 50% power and 100% power"""
import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP

# Constants
F = 96485  # Faraday's constant (C/mol)
M_air = 0.02897  # Molar mass of air (kg/mol)
M_H2 = 0.002016  # Molar mass of hydrogen in kg/mol
M_N2 = 0.0280134  # Molar mass of nitrogen in kg/mol
M_H2O = 0.018015  # Molar mass of water (kg/mol)
T_ref = 298.15  # Reference temperature (K)
P_ref = 101325  # Reference pressure (Pa)
O2_fraction = 0.21  # Molar fraction of oxygen in air

# Operating points data from the table
data = [
    {"current": 20, "stoich": 7.4, "H2/N2": (90, 10), "P_cathode_in": 110000, "T": 333.15},
    {"current": 300, "stoich": 1.0, "H2/N2": (80, 20), "P_cathode_in": 200000, "T": 333.15},
    {"current": 600, "stoich": 0.5, "H2/N2": (70, 30), "P_cathode_in": 260000, "T": 333.15},
]

# Given values
delta_p_anode_cathode = 20000  # Pressure difference between anode and cathode (20 kPa)
delta_p_stack = 20000  # Stack pressure drop (20 kPa)
N_cells = 455  # Number of cells

# Calculate mass flow and corrected mass flow for H2/N2 mixture
results_h2_n2 = []
for point in data:
    # Calculate anode pressures
    P_anode_in = point["P_cathode_in"] + delta_p_anode_cathode
    P_anode_out = P_anode_in - delta_p_stack

    # Gas mixture fractions
    H2_fraction = point["H2/N2"][0]
    N2_fraction = point["H2/N2"][1]

    # Hydrogen mass flow
    m_dot_H2 = (point["current"] * N_cells * point["stoich"]) / (2 * F) * M_H2

    # Nitrogen mass flow
    m_dot_N2 = m_dot_H2 * (N2_fraction / H2_fraction) * (M_N2 / M_H2)

    # Calculate water vapor mass flow assuming RH = 100%
    T = point["T"]  # Temperature in K
    P_total = point["P_cathode_in"]  # Total pressure in Pa

    # 1. Saturation pressure of water vapor at T
    P_sat = CP.PropsSI('P', 'T', T, 'Q', 1, 'Water')  # Pa

    # 2. Partial pressure of water vapor (100% RH)
    P_H2O = P_sat

    # 3. Molar fraction of water vapor
    y_H2O = P_H2O / P_total

    # 4. Molar fractions of H2 and N2
    y_H2 = (H2_fraction / 100) * (1 - y_H2O)
    y_N2 = (N2_fraction / 100) * (1 - y_H2O)

    # 5. Molar mass of the gas mixture
    M_mix = y_H2 * M_H2 + y_N2 * M_N2 + y_H2O * M_H2O

    # 6. Water vapor mass flow rate
    m_dot_vapor = (y_H2O / M_mix) * (m_dot_H2 + m_dot_N2) * M_H2O

    # Total mass flow in g/s
    m_dot_total = (m_dot_H2 + m_dot_N2 + m_dot_vapor) * 1000  # Convert to g/s

    # Pressure ratio
    P_ratio = P_anode_in / P_anode_out

    # Corrected mass flow in g/s
    m_dot_corr = m_dot_total * (P_ref / P_anode_out) * ((point["T"] / T_ref) ** 0.5)

    results_h2_n2.append({
        "current": point["current"],
        "stoich": point["stoich"],
        "P_anode_in": P_anode_in,
        "P_anode_out": P_anode_out,
        "P_ratio": P_ratio,
        "m_dot_total": m_dot_total,
        "m_dot_corr": m_dot_corr,
        "m_dot_vapor": m_dot_vapor * 1000,  # Convert to g/s
        "gas_mix": point["H2/N2"]
    })


# Calculate mass flow and corrected mass flow for Air
results_air = []
for point in data:
    # Calculate anode pressures for air
    P_anode_in = point["P_cathode_in"] + delta_p_anode_cathode
    P_anode_out = P_anode_in - delta_p_stack

    # Use the corrected formula to calculate air flow rates
    air_flow_mol_s = (
        point["current"] * N_cells * point["stoich"]
        / (4 * F * O2_fraction)
    )
    air_flow_kg_s = air_flow_mol_s * M_air

    # Total air mass flow in g/s
    m_dot_air_total = air_flow_kg_s * 1000  # Convert to g/s
    print(f"m_dot_air_total: { m_dot_air_total :.4f} g/s")

    # Pressure ratio for air
    P_ratio_air =P_anode_in/P_anode_out
    print(f"P_anode_out: {P_anode_out:.4f} g/s")

    # Corrected mass flow in g/s for air
    m_dot_corr_air = m_dot_air_total * (P_ref / P_anode_out) * ((point["T"] / T_ref) ** 0.5)

    print(f"m_dot_corr_air: {m_dot_corr_air:.4f} g/s")

    results_air.append({
        "current": point["current"],
        "stoich": point["stoich"],
        "P_anode_in": P_anode_in,
        "P_anode_out": P_anode_out,
        "P_ratio": P_ratio_air,
        "m_dot_total": m_dot_air_total,
        "m_dot_corr": m_dot_corr_air,
        "gas_mix": "Air"
    })

# Separate data for plotting
pressure_ratios_h2_n2 = [r["P_ratio"] for r in results_h2_n2]
corrected_mass_flows_h2_n2 = [r["m_dot_corr"] for r in results_h2_n2]
pressure_ratios_air = [r["P_ratio"] for r in results_air]
corrected_mass_flows_air = [r["m_dot_corr"] for r in results_air]

# Plot for H2/N2 Mixture
plt.figure(figsize=(10, 6))
plt.plot(corrected_mass_flows_h2_n2, pressure_ratios_h2_n2, marker="o", label="H2/N2/H2O Mixture")
for r in results_h2_n2:
    plt.text(r["m_dot_corr"] +0.001 , r["P_ratio"] , f"{r['current']}A, {r['gas_mix'][0]}/{r['gas_mix'][1]}", fontsize=10, color="blue")
plt.xlabel("Corrected Mass Flow (g/s)")
plt.ylabel("Pressure Ratio")
plt.title("Pressure Ratio vs. Corrected Mass Flow (H2/N2/H2O Mixture)")
plt.legend()
plt.grid()
plt.show()

# Print results for H2/N2 Mixture
print("H2/N2/H2O Mixture Results:")
for res in results_h2_n2:
    print(f"Current: {res['current']} A, Stoich: {res['stoich']}")
    print(f"  Pressure Ratio: {res['P_ratio']:.2f}")
    print(f"  Mass Flow: {res['m_dot_total']:.2f} g/s")
    print(f"  Corrected Mass Flow: {res['m_dot_corr']:.2f} g/s")
    print(f"  Gas Mix: {res['gas_mix'][0]}/{res['gas_mix'][1]}")
    print()


# Separate data for plotting
pressure_ratios_air = [r["P_ratio"] for r in results_air]
corrected_mass_flows_air = [r["m_dot_corr"] for r in results_air]

# Plot for Air
plt.figure(figsize=(10, 6))
plt.plot(corrected_mass_flows_air, pressure_ratios_air, marker="x", label="Air")
for r in results_air:
    plt.text(r["m_dot_corr"] + 0.001, r["P_ratio"], f"{r['current']}A, {r['gas_mix']}", fontsize=10, color="blue")
plt.xlabel("Corrected Mass Flow (g/s)")
plt.ylabel("Pressure Ratio")
plt.title("Pressure Ratio vs. Corrected Mass Flow (Air)")
plt.legend()
plt.grid()
plt.show()

# Print results for Air
print("Air Results:")
for res in results_air:
    print(f"Current: {res['current']} A, Stoich: {res['stoich']}")
    print(f"  Pressure Ratio: {res['P_ratio']:.2f}")
    print(f"  Mass Flow: {res['m_dot_total']:.2f} g/s")
    print(f"  Corrected Mass Flow: {res['m_dot_corr']:.2f} g/s")
    print(f"  Gas Mix: {res['gas_mix']}")
    print()




