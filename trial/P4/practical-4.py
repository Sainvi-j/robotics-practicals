import numpy as np

def rotation_x(theta_deg):
    """Rotation matrix about X-axis (degrees)"""
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([
        [1,   0,    0],
        [0,   c,   -s],
        [0,   s,    c]
    ])
    return R

def rotation_y(theta_deg):
    """Rotation matrix about Y-axis"""
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([
        [ c,  0,   s],
        [ 0,  1,   0],
        [-s,  0,   c]
    ])
    return R

def rotation_z(theta_deg):
    """Rotation matrix about Z-axis"""
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([
        [c,  -s,  0],
        [s,   c,  0],
        [0,   0,  1]
    ])
    return R

def homogeneous_transform(R, translation=np.array([0., 0., 0.])):
    """Build 4x4 homogeneous matrix from 3x3 rotation + 3x1 translation"""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation
    return T

# Main part - examples

# Test point in homogeneous coordinates (x, y, z, 1)
point = np.array([2.0, 3.0, 4.0, 1.0])
print("Original point:")
print(point[:3], "\n")

# Rotation about X-axis by 90° 
Rx = rotation_x(90)
Tx = homogeneous_transform(Rx)
new_point_x = Tx @ point
print("After 90° rotation about X-axis:")
print("Rotation matrix Rx:\n", Rx)
print("Homogeneous Tx:\n", Tx)
print("New point:", new_point_x[:3], "\n")

# Rotation about Y-axis by 90° 
Ry = rotation_y(90)
Ty = homogeneous_transform(Ry)
new_point_y = Ty @ point
print("After 90° rotation about Y-axis:")
print("Rotation matrix Ry:\n", Ry)
print("Homogeneous Ty:\n", Ty)
print("New point:", new_point_y[:3], "\n")

# Rotation about Z-axis by 90° 
Rz = rotation_z(90)
Tz = homogeneous_transform(Rz)
new_point_z = Tz @ point
print("After 90° rotation about Z-axis:")
print("Rotation matrix Rz:\n", Rz)
print("Homogeneous Tz:\n", Tz)
print("New point:", new_point_z[:3], "\n")

# Bonus: Combined rotation (Z then X) + small translation
R_combined = rotation_x(30) @ rotation_z(45)   # Note: order matters! (right-to-left application)
T_combined = homogeneous_transform(R_combined, translation=[1, 0, 2])
new_point_combined = T_combined @ point
print("Combined (Z 45° → X 30°) + translate (1,0,2):")
print("Final T:\n", T_combined)
print("New point:", new_point_combined[:3])