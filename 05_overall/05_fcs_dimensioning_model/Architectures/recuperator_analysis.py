"""
Recuperator Heat Exchanger Analysis
Calculates outlet temperature on secondary/cold side using effectiveness method
"""

def recuperator_analysis():
    """
    Calculate recuperator secondary outlet temperature using effectiveness method

    Returns:
        float: Secondary outlet temperature in °C
    """

    # Given data
    T1_primary_inlet = 260  # °C - Compressor outlet/Primary inlet
    T2_primary_outlet = 110  # °C - Primary outlet
    T3_secondary_inlet = 70  # °C - Secondary inlet

    m_dot_primary = 0.16  # kg/s - Primary mass flow rate
    m_dot_secondary = 0.129  # kg/s - Secondary mass flow rate

    effectiveness =  0.789  # 90% boundary effectiveness

    cp_air = 1005  # J/kg·K - Specific heat of air at constant pressure

    print(f"\nGiven Data:")
    print(f"Primary inlet temperature (T1): {T1_primary_inlet}°C")
    print(f"Primary outlet temperature (T2): {T2_primary_outlet}°C")
    print(f"Secondary inlet temperature (T3): {T3_secondary_inlet}°C")
    print(f"Primary mass flow rate: {m_dot_primary} kg/s")
    print(f"Secondary mass flow rate: {m_dot_secondary} kg/s")
    print(f"Effectiveness: {effectiveness*100}%")
    print(f"Specific heat of air: {cp_air} J/kg·K")

    # Calculate heat capacity rates
    C_primary = m_dot_primary * cp_air  # W/K
    C_secondary = m_dot_secondary * cp_air  # W/K

    print(f"\n=== HEAT CAPACITY RATES ===")
    print(f"Primary side (Cp): {C_primary:.1f} W/K")
    print(f"Secondary side (Cs): {C_secondary:.1f} W/K")

    # Determine minimum heat capacity rate
    C_min = min(C_primary, C_secondary)
    C_max = max(C_primary, C_secondary)

    print(f"Minimum (Cmin): {C_min:.1f} W/K")
    print(f"Maximum (Cmax): {C_max:.1f} W/K")

    # Calculate maximum possible heat transfer
    Q_max = C_min * (T1_primary_inlet - T3_secondary_inlet)

    print(f"\n=== HEAT TRANSFER CALCULATIONS ===")
    print(f"Maximum possible heat transfer (Qmax): {Q_max:.1f} W")

    # Calculate actual heat transfer using effectiveness
    Q_actual = effectiveness * Q_max
    print(f"Actual heat transfer (Q): {Q_actual:.1f} W")

    # Calculate secondary outlet temperature
    T4_secondary_outlet = T3_secondary_inlet + Q_actual / C_secondary


    return T4_secondary_outlet

def turbine_analysis(T_in, P_in, P_out, m_dot, eta_turbine=0.85):
    """
    Calculate turbine outlet temperature and power output
    Args:
        T_in: Inlet temperature (°C)
        P_in: Inlet pressure (bar)
        P_out: Outlet pressure (bar)
        m_dot: Mass flow rate (kg/s)
        eta_turbine: Isentropic efficiency (0-1)
    Returns:
        Tuple: (T_out_actual (°C), Power (W))
    """
    # Constants for air
    gamma = 1.4  # Isentropic exponent
    cp = 1005  # J/kg·K

    # Convert temperatures to Kelvin
    T_in_K = T_in + 273.15

    # Isentropic expansion
    PR = P_in / P_out  # Pressure ratio
    T_out_isen_K = T_in_K / (PR ** ((gamma - 1)/gamma))
    T_out_isen = T_out_isen_K - 273.15  # °C

    # Actual outlet temperature
    T_out_actual_K = T_in_K - eta_turbine * (T_in_K - T_out_isen_K)
    T_out_actual = T_out_actual_K - 273.15  # °C

    # Power output
    Power = m_dot * cp * (T_in_K - T_out_actual_K)  # W

    return T_out_actual, Power


def compressor_analysis(T_in, P_in, P_out, m_dot, eta_compressor=0.65):
    """
    Calculate compressor outlet temperature and power input.
    Args:
        T_in: Inlet temperature (°C)
        P_in: Inlet pressure (bar)
        P_out: Outlet pressure (bar)
        m_dot: Mass flow rate (kg/s)
        eta_compressor: Isentropic efficiency (0-1)
    Returns:
        Tuple: (T_out_actual (°C), Power (W))
    """
    gamma = 1.4  # Isentropic exponent for air
    cp = 1005    # J/kg·K

    # Convert to Kelvin
    T_in_K = T_in + 273.15

    # Isentropic compression
    PR = P_out / P_in  # Pressure ratio
    T_out_isen_K = T_in_K * (PR ** ((gamma - 1)/gamma))
    T_out_isen = T_out_isen_K - 273.15  # °C

    # Actual outlet temperature
    T_out_actual_K = T_in_K + (T_out_isen_K - T_in_K) / eta_compressor
    T_out_actual = T_out_actual_K - 273.15  # °C

    # Power input
    Power = m_dot * cp * (T_out_actual_K - T_in_K)  # W

    return T_out_actual, Power


def sensitivity_analysis():
    """
    Perform sensitivity analysis on key parameters
    """
    print(f"\n{'='*50}")
    print("SENSITIVITY ANALYSIS")
    print(f"{'='*50}")

    # Base case
    base_effectiveness = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    base_T3 = 70
    base_m_secondary = 0.129
    cp_air = 1005

    print(f"\nEffect of Effectiveness on Secondary Outlet Temperature:")
    print(f"{'Effectiveness (%)':<20} {'T4 (°C)':<10}")
    print("-" * 30)

    for eff in base_effectiveness:
        C_min = min(0.16 * cp_air, base_m_secondary * cp_air)
        Q_max = C_min * (260 - base_T3)
        Q_actual = eff * Q_max
        T4 = base_T3 + Q_actual / (base_m_secondary * cp_air)
        print(f"{eff*100:<20.0f} {T4:<10.1f}")



if __name__ == "__main__":
    print("=== RECUPERATOR + TURBINE ANALYSIS ===")

    # Recuperator analysis
    T4 = recuperator_analysis()
    print(f"\nRecuperator secondary outlet temp (T4): {T4:.1f}°C")

    # Turbine analysis
    P_in_turb = 2.44  # bar
    P_out_turb = 0.64  # bar
    m_dot_turbine = 0.129  # kg/s
    eta_turbine = 0.82  # 85% efficiency

    T_out_turb, Power_turb = turbine_analysis(T4, P_in_turb, P_out_turb, m_dot_turbine, eta_turbine)

    print("\n=== TURBINE PERFORMANCE ===")
    print(f"Inlet temperature: {T4:.1f}°C")
    print(f"Inlet pressure: {P_in_turb} bar")
    print(f"Outlet pressure: {P_out_turb} bar")
    print(f"Isentropic efficiency: {eta_turbine * 100:.0f}%")
    print(f"\nOutlet temperature: {T_out_turb:.1f}°C")
    print(f"Power output: {Power_turb / 1000:.2f} kW")

    # Compressor analysis
    T_in_comp = 16.3  # °C (ambient temperature)
    P_in_comp = 0.634  # bar
    P_out_comp = 2.88  # bar
    m_dot_compressor = 0.16  # kg/s
    eta_compressor = 0.65  # 65% efficiency

    T_out_comp, Power_comp = compressor_analysis(T_in_comp, P_in_comp, P_out_comp, m_dot_compressor, eta_compressor)

    print("\n=== COMPRESSOR PERFORMANCE ===")
    print(f"Inlet temperature: {T_in_comp}°C")
    print(f"Inlet pressure: {P_in_comp} bar")
    print(f"Outlet pressure: {P_out_comp} bar")
    print(f"Isentropic efficiency: {eta_compressor * 100:.0f}%")
    print(f"\nOutlet temperature: {T_out_comp:.1f}°C")
    print(f"Power input: {Power_comp / 1000:.2f} kW")

    # Net power output
    Net_power =  Power_comp - Power_turb
    print(f"\n=== NET POWER OUTPUT ===")
    print(f"Net power: {Net_power / 1000:.2f} kW")

    # Sensitivity analysis
    sensitivity_analysis()
