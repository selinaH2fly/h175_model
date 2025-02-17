import numpy as np
import matplotlib.pyplot as plt

# Constants
rho_p = 1000  # Water Particle density (kg/m^3)
rho_f = 0.6915  # mixed gas density  h2 & N2(kg/m^3)
mu = 1.32e-5   # mixed gas h2 & N2 viscosity (Pa·s)
g = 9.80665  # Gravitational acceleration (m/s^2)
U = 35 # Gas velocity (m/s)
R = 0.06  # Radius of curvature (m)
pipe_radius = 0.02  # Pipe radius (m)
pipe_angle = 180  # Total angle of curvature (degrees)
pipe_angle_rad = np.radians(pipe_angle)  # Convert angle from degrees to radians

# Particle diameters to simulate (in meters)
diameters = [5e-6, 10e-6, 30e-6, 50e-6]

# Time step and simulation parameters
dt = 0.001  # Time step (s)
epsilon = 1e-10  # Small value to avoid division by zero

# Function to calculate Reynolds number
def calculate_re(U_p, d_p):
    return (rho_f * d_p * np.abs(U_p - U)) / (mu + epsilon)

# Function to calculate drag coefficient (Schiller-Naumann model)
def calculate_cd(Re):
    if Re < epsilon:
        return 24  # Stokes' drag when Re is very small
    elif Re < 1000:
        return (24 / Re) * (1 + 0.15 * Re**0.687)
    else:
        return 0.44

# Function to track particles in the curved pipe until they hit the outer wall
def track_particle(d_p):
    theta = 0  # Initial angle (degrees)
    theta_rad = np.radians(theta)  # Convert to radians
    r_p = R  # Start at the centerline of the curved pipe
    U_p = U  # Initial particle velocity (m/s)
    
    theta_list = [theta]  # Store angles, starting from 0 degrees
    d_list = [d_p * 1e6]  # Store particle diameters (in micrometers)
    
    while theta < pipe_angle:  # Track until the particle hits the wall or completes 180 degrees
        # Calculate Reynolds number and drag coefficient
        Re = calculate_re(U_p, d_p)
        Cd = calculate_cd(Re)
        
        # Force balance equation
        drag_force = ((3 * mu * Cd * Re) * (U - U_p) / (4 * rho_p * d_p**2) ) 
        gravity_force = ((rho_p - rho_f) / rho_p) * g
        centrifugal_force = (U_p**2 / r_p) # Include particle mass
        
        # Update particle velocity
        dUp_dt = drag_force + gravity_force + centrifugal_force
        U_p += dUp_dt * dt
        
        # Update radial position (considering curvature)
        # Radial velocity component considering particle's curved path
        dr_p_dt = U_p * np.sin(theta_rad) # Correct radial velocity component (along the path)
        r_p += dr_p_dt * dt
        
        # Update angular position
        dtheta_dt = U_p / r_p  # Angular velocity (rad/s)
        theta_rad += dtheta_dt * dt
        theta = np.degrees(theta_rad)  # Convert back to degrees

        if theta > 180:
            theta = 180
        elif theta < 0: 
            theta = 0

        # Stop if the particle hits the outer wall
        if r_p >= (R + pipe_radius):  
            break
        
        # Store results
        theta_list.append(theta)
        d_list.append(d_p * 1e6)  # Convert diameter to micrometers
    
    return theta_list, d_list

# Plot results
fig, ax = plt.subplots(figsize=(10, 6))

for d in diameters:
    angles, droplet_sizes = track_particle(d)
    if angles and droplet_sizes:
        ax.plot(angles, droplet_sizes, label=f'd = {d*1e6:.0f} μm')

ax.set_xlabel("Angle (degrees)")
ax.set_ylabel("Droplet Size (μm)")
ax.set_title("Droplet Sizes vs. Angle in Curved Pipe (Until Outer Wall)")
ax.legend()
ax.grid()
plt.show()
