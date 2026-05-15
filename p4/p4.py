import numpy as np

def rotation_x(theta_deg):
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [1,  0,   0],
        [0,  c,  -s],
        [0,  s,   c]
    ])

def rotation_y(theta_deg):
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [ c,  0,  s],
        [ 0,  1,  0],
        [-s,  0,  c]
    ])

def rotation_z(theta_deg):
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -s,  0],
        [s,  c,  0],
        [0,  0,  1]
    ])

def homogeneous_transform(R, translation=np.zeros(3)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation
    return T

def print_matrix(name, matrix):
    print(f"\n{name}:")
    print(np.round(matrix, 4))

# ====================== MAIN MENU ======================
print("="*60)
print("          PRACTICAL 4: FUNDAMENTAL ROTATIONS")
print("="*60)

# Get point from user
print("\nEnter the coordinates of the point (x, y, z):")
x = float(input("x = "))
y = float(input("y = "))
z = float(input("z = "))

point = np.array([x, y, z, 1.0])   # Homogeneous coordinates

print(f"\nOriginal Point: [{x}, {y}, {z}]")

while True:
    print("\n" + "="*50)
    print("                  MENU")
    print("="*50)
    print("1. Rotate about X-axis")
    print("2. Rotate about Y-axis")
    print("3. Rotate about Z-axis")
    print("4. Combined Rotations (Multiple axes)")
    print("5. Change the Point")
    print("6. Exit")
    print("="*50)

    choice = input("\nEnter your choice (1-6): ").strip()

    if choice == '6':
        print("Exiting program. Good luck with your practical!")
        break

    elif choice == '5':
        print("\nEnter new point coordinates:")
        x = float(input("x = "))
        y = float(input("y = "))
        z = float(input("z = "))
        point = np.array([x, y, z, 1.0])
        print(f"Point updated to: [{x}, {y}, {z}]")
        continue

    elif choice in ['1', '2', '3']:
        angle = float(input("Enter rotation angle in degrees: "))
        
        if choice == '1':
            R = rotation_x(angle)
            axis_name = "X-axis"
        elif choice == '2':
            R = rotation_y(angle)
            axis_name = "Y-axis"
        else:
            R = rotation_z(angle)
            axis_name = "Z-axis"

        T = homogeneous_transform(R)
        
        new_point = T @ point
        
        print(f"\n--- Rotation about {axis_name} by {angle}° ---")
        print_matrix("Rotation Matrix R", R)
        print_matrix("Homogeneous Transformation Matrix T", T)
        print(f"Transformed Point: [{new_point[0]:.4f}, {new_point[1]:.4f}, {new_point[2]:.4f}]")

    elif choice == '4':
        print("\n--- Combined Rotations ---")
        print("Enter rotations in the order you want to apply (right to left in matrix multiplication)")
        
        R_total = np.eye(3)  # Start with identity
        
        num = int(input("How many rotations do you want to combine? (max 3): "))
        for i in range(num):
            print(f"\nRotation {i+1}:")
            axis = input("Enter axis (X/Y/Z): ").strip().upper()
            angle = float(input("Enter angle in degrees: "))
            
            if axis == 'X':
                R = rotation_x(angle)
            elif axis == 'Y':
                R = rotation_y(angle)
            elif axis == 'Z':
                R = rotation_z(angle)
            else:
                print("Invalid axis! Skipping...")
                continue
                
            R_total = R @ R_total   # Apply new rotation (right to left)
        
        T = homogeneous_transform(R_total)
        new_point = T @ point
        
        print("\n--- Final Combined Result ---")
        print_matrix("Combined Rotation Matrix R", R_total)
        print_matrix("Final Homogeneous Matrix T", T)
        print(f"Final Transformed Point: [{new_point[0]:.4f}, {new_point[1]:.4f}, {new_point[2]:.4f}]")

    else:
        print("Invalid choice! Please select 1 to 6.")

    input("\nPress Enter to continue...")