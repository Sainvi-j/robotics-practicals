import numpy as np

# ────────────────────────────────────────────────
# 2-Link Planar Robot Arm – Forward Kinematics → Arm Matrix
# ────────────────────────────────────────────────

def dh_homogeneous(theta, d, a, alpha):
    """Standard DH transformation matrix (theta in radians)"""
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    A = np.array([
        [ct,   -st*ca,   st*sa,   a*ct],
        [st,    ct*ca,  -ct*sa,   a*st],
        [ 0,      sa,      ca,     d  ],
        [ 0,       0,       0,     1  ]
    ])
    return A

# ── DH Parameters for 2-link planar arm ───────────────
# Link 1: revolute, a1 = L1, alpha=0, d=0
# Link 2: revolute, a2 = L2, alpha=0, d=0

L1 = 1.0  # m
L2 = 1.0  # m

theta1 = np.deg2rad(30)   # Joint 1 angle
theta2 = np.deg2rad(45)   # Joint 2 angle

# Individual transformation matrices
A1 = dh_homogeneous(theta1, d=0, a=L1, alpha=0)
A2 = dh_homogeneous(theta2, d=0, a=L2, alpha=0)

# Arm matrix = base to EE = A1 * A2
arm_matrix = A1 @ A2

# End-effector position from arm matrix
px, py, pz = arm_matrix[:3, 3]

print("=== 2-Link Planar Arm ===")
print("Joint angles: θ1 = 30°, θ2 = 45°")
print("\nA1 (frame 0 to 1):\n", np.round(A1, 4))
print("\nA2 (frame 1 to 2):\n", np.round(A2, 4))
print("\nArm Matrix (0T2 - base to end-effector):\n", np.round(arm_matrix, 4))
print(f"\nEnd-Effector Position: x = {px:.4f} m, y = {py:.4f} m, z = {pz:.4f} m")