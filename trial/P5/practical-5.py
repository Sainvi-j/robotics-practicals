import numpy as np
import matplotlib.pyplot as plt

# Step 1: Define Robot Parameters (2-link planar arm)
L1 = 1.0  # Length of link 1 (m)
L2 = 1.0  # Length of link 2 (m)
q = np.deg2rad([30, 45])  # Joint angles: theta1=30°, theta2=45° (convert to rad)
q_dot = np.array([0.5, 0.3])  # Joint velocities: 0.5 rad/s, 0.3 rad/s

print("=== Robot Configuration ===")
print("Joint angles q (rad):", q)
print("Joint velocities q_dot (rad/s):", q_dot)
print()

# Step 2: Forward Kinematics (EE Position)
theta1, theta2 = q[0], q[1]
x_ee = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
y_ee = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
ee_pos = np.array([x_ee, y_ee])

print("=== End-Effector Position ===")
print("EE position (x, y):", ee_pos)
print()

# Step 3: Compute Jacobian Matrix J (2x2 for planar linear velocity)
# Partial derivatives
s1 = np.sin(theta1)
c1 = np.cos(theta1)
s12 = np.sin(theta1 + theta2)
c12 = np.cos(theta1 + theta2)

J = np.array([
    [-L1 * s1 - L2 * s12,  -L2 * s12],  # ∂x/∂θ1, ∂x/∂θ2
    [ L1 * c1 + L2 * c12,   L2 * c12 ]   # ∂y/∂θ1, ∂y/∂θ2
])

print("=== Jacobian Matrix J ===")
print("J (linear velocity part):\n", np.round(J, 3))
print()

# Step 4: Compute End-Effector Velocity v_ee = J * q_dot
v_ee_linear = J @ q_dot  # [v_x, v_y]
# For planar: angular ω_z = q_dot[0] + q_dot[1]
omega_z = q_dot[0] + q_dot[1]
v_ee_full = np.append(v_ee_linear, omega_z)  # [v_x, v_y, ω_z] for simplicity

print("=== End-Effector Velocity ===")
print("Linear velocity (v_x, v_y) m/s:", np.round(v_ee_linear, 3))
print("Angular velocity ω_z (rad/s):", np.round(omega_z, 3))
print("Full v_ee:", np.round(v_ee_full, 3))
print()

# Step 5: Visualization (Arm + Velocity Vector)
# Joint positions
p0 = np.array([0, 0])  # Base
p1 = np.array([L1 * np.cos(theta1), L1 * np.sin(theta1)])  # Elbow
p2 = ee_pos  # EE

plt.figure(figsize=(8, 6))
plt.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], 'bo-', linewidth=3, markersize=8)
plt.plot(p0[0], p0[1], 'go', markersize=10, label='Base')
plt.plot(p1[0], p1[1], 'ro', markersize=8, label='Elbow')
plt.plot(p2[0], p2[1], 'mo', markersize=10, label='End-Effector')
# Velocity arrow at EE (scale for visibility)
scale = 0.5  # Arrow length scale
plt.arrow(p2[0], p2[1], v_ee_linear[0] * scale, v_ee_linear[1] * scale,
          head_width=0.05, head_length=0.05, fc='r', ec='r', linewidth=2)
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('2-Link Planar Arm with End-Effector Velocity')
plt.grid(True)
plt.axis('equal')
plt.legend()
plt.xlim(-0.5, 2.5)
plt.ylim(-0.5, 2.5)
plt.savefig('arm_velocity.png')  # Save for report
plt.show()

# For Saving outputs to files
np.savetxt('jacobian.txt', J, fmt='%.4f', header='Jacobian Matrix')
np.savetxt('velocity.txt', v_ee_linear.reshape(1, -1), fmt='%.4f', header='Linear Velocity [vx vy]')
print("Outputs saved: jacobian.txt, velocity.txt, arm_velocity.png")