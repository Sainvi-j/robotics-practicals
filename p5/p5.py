import numpy as np
import matplotlib.pyplot as plt
import os

# Create output folder for plots
output_dir = "practical_5_outputs"
os.makedirs(output_dir, exist_ok=True)

def compute_jacobian(theta1, theta2, L1=1.0, L2=1.0):
    """Compute 2x2 Jacobian for 2-link planar robot"""
    s1 = np.sin(theta1)
    c1 = np.cos(theta1)
    s12 = np.sin(theta1 + theta2)
    c12 = np.cos(theta1 + theta2)

    J = np.array([
        [-L1 * s1 - L2 * s12,  -L2 * s12],
        [ L1 * c1 + L2 * c12,   L2 * c12]
    ])
    return J

def plot_arm_with_velocity(theta1, theta2, vx, vy, L1=1.0, L2=1.0, filename="velocity_plot.png"):
    """Plot the robotic arm and velocity vector"""
    theta1_rad = np.deg2rad(theta1)
    theta2_rad = np.deg2rad(theta2)

    # Joint positions
    p0 = np.array([0, 0])
    p1 = np.array([L1 * np.cos(theta1_rad), L1 * np.sin(theta1_rad)])
    p2 = p1 + np.array([L2 * np.cos(theta1_rad + theta2_rad), L2 * np.sin(theta1_rad + theta2_rad)])

    plt.figure(figsize=(8, 8))
    
    # Plot arm links
    plt.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], 'b-o', linewidth=4, markersize=10, label='Robot Arm')
    
    # Plot base and end-effector
    plt.plot(p0[0], p0[1], 'go', markersize=12, label='Base (Frame 0)')
    plt.plot(p2[0], p2[1], 'mo', markersize=12, label='End-Effector')

    # Plot velocity vector at end-effector
    scale = 0.4  # Scale for better visibility
    plt.arrow(p2[0], p2[1], vx * scale, vy * scale,
              head_width=0.08, head_length=0.12, fc='red', ec='red', linewidth=2.5, label='Velocity Vector')

    # Add velocity text
    plt.text(p2[0] + vx*scale*1.1, p2[1] + vy*scale*1.1, 
             f'({vx:.3f}, {vy:.3f}) m/s', color='red', fontsize=11, fontweight='bold')

    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(f'2-Link Planar Robot - End Effector Velocity\nθ₁ = {theta1}°, θ₂ = {theta2}°', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.legend()

    # Save plot
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved as: {save_path}")
    plt.show()

# ====================== MAIN PROGRAM ======================
print("=" * 70)
print("          PRACTICAL 5: VELOCITY OF A POINT ON A FRAME")
print("=" * 70)
print("          (2-Link Planar Robotic Arm using Jacobian)")

while True:
    print("\n" + "="*60)
    print("                        MENU")
    print("="*60)
    print("1. Calculate End-Effector Velocity")
    print("2. Change Link Lengths (L1 & L2)")
    print("3. View Last Saved Plot")
    print("4. Exit")
    print("="*60)

    choice = input("\nEnter your choice (1-4): ").strip()

    if choice == '4':
        print("\nThank you! Exiting Practical 5 program.")
        break

    elif choice == '2':
        L1 = float(input("Enter new length of Link 1 (L1 in meters): "))
        L2 = float(input("Enter new length of Link 2 (L2 in meters): "))
        print(f"Link lengths updated: L1 = {L1}m, L2 = {L2}m")
        continue

    elif choice == '1':
        # Get user inputs
        print("\n--- Enter Joint Angles and Velocities ---")
        theta1 = float(input("Enter θ₁ (Joint 1 angle in degrees): "))
        theta2 = float(input("Enter θ₂ (Joint 2 angle in degrees): "))
        theta1_dot = float(input("Enter θ̇₁ (Joint 1 velocity in rad/s): "))
        theta2_dot = float(input("Enter θ̇₂ (Joint 2 velocity in rad/s): "))

        L1 = float(input("\nEnter L1 (length of first link in m) [default 1.0]: ") or 1.0)
        L2 = float(input("Enter L2 (length of second link in m) [default 1.0]: ") or 1.0)

        # Convert angles to radians for calculation
        theta1_rad = np.deg2rad(theta1)
        theta2_rad = np.deg2rad(theta2)

        # Compute Jacobian
        J = compute_jacobian(theta1_rad, theta2_rad, L1, L2)

        # Compute velocity
        q_dot = np.array([theta1_dot, theta2_dot])
        v = J @ q_dot
        vx, vy = v

        # Angular velocity (for planar arm)
        omega_z = theta1_dot + theta2_dot

        # Display Results
        print("\n" + "="*50)
        print("                    RESULTS")
        print("="*50)
        print(f"Link Lengths     : L1 = {L1}m, L2 = {L2}m")
        print(f"Joint Angles     : θ₁ = {theta1}°, θ₂ = {theta2}°")
        print(f"Joint Velocities : θ̇₁ = {theta1_dot} rad/s, θ̇₂ = {theta2_dot} rad/s")
        print(f"\nJacobian Matrix J:\n{np.round(J, 4)}")
        print(f"\nEnd-Effector Linear Velocity:")
        print(f"   vx = {vx:.4f} m/s")
        print(f"   vy = {vy:.4f} m/s")
        print(f"Angular Velocity (ω_z) = {omega_z:.4f} rad/s")
        print("="*50)

        # Generate and save plot
        filename = f"velocity_theta1_{theta1}_theta2_{theta2}.png"
        plot_arm_with_velocity(theta1, theta2, vx, vy, L1, L2, filename)

        # Save text results
        with open(os.path.join(output_dir, "velocity_results.txt"), "a") as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"θ₁={theta1}°, θ₂={theta2}° | L1={L1}, L2={L2}\n")
            f.write(f"vx = {vx:.4f} m/s, vy = {vy:.4f} m/s, ωz = {omega_z:.4f} rad/s\n")

    elif choice == '3':
        print(f"\nOpening output folder: {output_dir}")
        print("Check the folder for saved plots and results.")

    else:
        print("Invalid choice! Please enter a number between 1 and 4.")

    input("\nPress Enter to continue...")