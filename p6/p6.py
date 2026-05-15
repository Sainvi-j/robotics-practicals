import numpy as np
import matplotlib.pyplot as plt
import os

# Create output folder
output_dir = "practical_6_outputs"
os.makedirs(output_dir, exist_ok=True)

def dh_homogeneous(theta, d, a, alpha):
    """Standard DH transformation matrix"""
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    A = np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,     sa,     ca,    d ],
        [0,      0,      0,    1 ]
    ])
    return A

def plot_arm_2link(theta1_deg, theta2_deg, L1=1.0, L2=1.0, filename="arm_matrix_plot.png"):
    """Plot 2-link arm"""
    theta1 = np.deg2rad(theta1_deg)
    theta2 = np.deg2rad(theta2_deg)
    
    p0 = np.array([0, 0])
    p1 = np.array([L1 * np.cos(theta1), L1 * np.sin(theta1)])
    p2 = p1 + np.array([L2 * np.cos(theta1 + theta2), L2 * np.sin(theta1 + theta2)])
    
    plt.figure(figsize=(8, 8))
    plt.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], 'b-o', linewidth=4, markersize=10, label='Robot Links')
    
    plt.plot(p0[0], p0[1], 'go', markersize=12, label='Base')
    plt.plot(p1[0], p1[1], 'ro', markersize=10, label='Elbow')
    plt.plot(p2[0], p2[1], 'mo', markersize=12, label='End-Effector')
    
    # End-effector orientation arrow
    arrow_length = 0.3
    total_angle = theta1 + theta2
    dx = arrow_length * np.cos(total_angle)
    dy = arrow_length * np.sin(total_angle)
    plt.arrow(p2[0], p2[1], dx, dy, head_width=0.08, color='red', label='EE X-axis')
    
    plt.xlabel('X (m)', fontsize=12)
    plt.ylabel('Y (m)', fontsize=12)
    plt.title(f'2-Link Planar Arm\nθ₁ = {theta1_deg}°, θ₂ = {theta2_deg}°', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.legend()
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.show()

# ====================== MAIN MENU ======================
print("="*75)
print("          PRACTICAL 6: ARM MATRIX FOR END EFFECTOR")
print("="*75)

L1 = 1.0
L2 = 1.0

while True:
    print("\n" + "="*60)
    print("                        MENU")
    print("="*60)
    print("1. Compute Arm Matrix (2-Link Planar)")
    print("2. Change Link Lengths (L1 & L2)")
    print("3. View Saved Plots & Results")
    print("4. Exit")
    print("="*60)

    choice = input("\nEnter your choice (1-4): ").strip()

    if choice == '4':
        print("\nExiting Practical 6. Good luck!")
        break

    elif choice == '2':
        L1 = float(input("Enter L1 (length of Link 1 in m): "))
        L2 = float(input("Enter L2 (length of Link 2 in m): "))
        print(f"Link lengths updated → L1 = {L1}m, L2 = {L2}m")
        continue

    elif choice == '1':
        print("\n--- Enter Joint Angles ---")
        theta1 = float(input("Enter θ₁ (Joint 1 angle in degrees): "))
        theta2 = float(input("Enter θ₂ (Joint 2 angle in degrees): "))

        theta1_rad = np.deg2rad(theta1)
        theta2_rad = np.deg2rad(theta2)

        A1 = dh_homogeneous(theta1_rad, d=0, a=L1, alpha=0)
        A2 = dh_homogeneous(theta2_rad, d=0, a=L2, alpha=0)

        arm_matrix = A1 @ A2

        px = arm_matrix[0, 3]
        py = arm_matrix[1, 3]
        pz = arm_matrix[2, 3]

        # Display on screen
        print("\n" + "="*60)
        print("                    RESULTS - ARM MATRIX")
        print("="*60)
        print(f"Link Lengths     : L1 = {L1}m, L2 = {L2}m")
        print(f"Joint Angles     : θ₁ = {theta1}°, θ₂ = {theta2}°")
        print("\nArm Matrix (⁰T₂):")
        print(np.round(arm_matrix, 4))
        print(f"\nEnd-Effector Position: x = {px:.4f} m, y = {py:.4f} m, z = {pz:.4f} m")
        print("="*60)

        # === FIXED: Safe file writing (no degree symbol) ===
        try:
            with open(os.path.join(output_dir, "arm_matrix_results.txt"), "a", encoding="utf-8") as f:
                f.write(f"\n{'='*50}\n")
                f.write(f"theta1={theta1} deg, theta2={theta2} deg | L1={L1}, L2={L2}\n")
                f.write(f"Arm Matrix:\n{np.round(arm_matrix, 4)}\n")
                f.write(f"Position: ({px:.4f}, {py:.4f}, {pz:.4f})\n")
            print("Results saved to arm_matrix_results.txt")
        except Exception as e:
            print(f"Note: Could not save to text file ({e})")

        # Save plot
        filename = f"arm_theta1_{theta1}_theta2_{theta2}.png"
        plot_arm_2link(theta1, theta2, L1, L2, filename)

    elif choice == '3':
        print(f"\nAll outputs saved in folder: {output_dir}")
        print("You can find plots (.png) and results (.txt) inside this folder.")

    else:
        print("Invalid choice! Please select 1 to 4.")

    input("\nPress Enter to continue...")