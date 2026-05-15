import numpy as np
import matplotlib.pyplot as plt
import os

# Create output folder
output_dir = "practical_7_ik_outputs"
os.makedirs(output_dir, exist_ok=True)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_deriv(a):
    return a * (1 - a)

print("="*80)
print("   PRACTICAL 7: BACKPROPAGATION FOR INVERSE KINEMATICS (Robotics Application)")
print("="*80)
print("Task: Train Neural Network to predict joint angles (θ1, θ2) from end-effector (x, y)")

# Default parameters
hidden_size = 8
learning_rate = 0.08
epochs = 12000

L1 = 1.0
L2 = 1.0

while True:
    print("\n" + "="*65)
    print("                        MENU")
    print("="*65)
    print("1. Train Neural Network for Inverse Kinematics")
    print("2. Change Training Parameters")
    print("3. Test with Custom (x, y) Position")
    print("4. View Last Training Plot")
    print("5. Exit")
    print("="*65)

    choice = input("\nEnter your choice (1-5): ").strip()

    if choice == '5':
        print("\nExiting Practical 7. All the best!")
        break

    elif choice == '2':
        hidden_size = int(input(f"Hidden neurons [current: {hidden_size}]: ") or hidden_size)
        learning_rate = float(input(f"Learning rate [current: {learning_rate}]: ") or learning_rate)
        epochs = int(input(f"Epochs [current: {epochs}]: ") or epochs)
        print("Parameters updated!")
        continue

    elif choice == '1':
        # Generate training data: Random end-effector positions within reachable workspace
        np.random.seed(42)
        n_samples = 1000
        
        # Generate random joint angles and compute forward kinematics
        theta1 = np.random.uniform(-np.pi, np.pi, n_samples)
        theta2 = np.random.uniform(-np.pi, np.pi, n_samples)
        
        x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
        y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
        
        X_train = np.column_stack((x, y))           # Input: (x, y)
        y_train = np.column_stack((theta1, theta2)) # Output: (θ1, θ2) in radians

        # Normalize output to [0,1] range for sigmoid
        y_train_norm = (y_train + np.pi) / (2 * np.pi)

        print(f"\nGenerating {n_samples} training samples for Inverse Kinematics...")

        # Initialize Network: 2 inputs → hidden → 2 outputs
        input_size = 2
        output_size = 2

        w1 = np.random.randn(input_size, hidden_size) * 0.5
        b1 = np.zeros((1, hidden_size))
        w2 = np.random.randn(hidden_size, output_size) * 0.5
        b2 = np.zeros((1, output_size))

        losses = []

        print("Starting training...\n")
        for epoch in range(epochs):
            # Forward Pass
            z1 = X_train @ w1 + b1
            a1 = sigmoid(z1)
            z2 = a1 @ w2 + b2
            a2 = sigmoid(z2)

            # Loss
            error = y_train_norm - a2
            loss = np.mean(np.abs(error))
            losses.append(loss)

            # Backpropagation
            delta2 = error * sigmoid_deriv(a2)
            delta1 = (delta2 @ w2.T) * sigmoid_deriv(a1)

            # Update weights
            w2 -= learning_rate * (a1.T @ delta2)
            b2 -= learning_rate * np.sum(delta2, axis=0, keepdims=True)
            w1 -= learning_rate * (X_train.T @ delta1)
            b1 -= learning_rate * np.sum(delta1, axis=0, keepdims=True)

            if epoch % 2000 == 0:
                print(f"Epoch {epoch:5d} | Loss = {loss:.6f}")

        print(f"\nTraining Completed! Final Loss = {loss:.6f}")

        # Plot Loss Curve
        plt.figure(figsize=(10, 6))
        plt.plot(losses[::30])
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Mean Absolute Error', fontsize=12)
        plt.title(f'Backpropagation for Inverse Kinematics\nHidden Neurons = {hidden_size} | Learning Rate = {learning_rate}')
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(output_dir, f"ik_backprop_hidden{hidden_size}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Loss plot saved: {plot_path}")
        plt.show()

        # Save results
        with open(os.path.join(output_dir, "ik_backprop_results.txt"), "w", encoding="utf-8") as f:
            f.write("PRACTICAL 7: Backpropagation for Inverse Kinematics\n")
            f.write(f"Hidden Neurons: {hidden_size} | Learning Rate: {learning_rate} | Epochs: {epochs}\n")
            f.write(f"Final Loss: {loss:.6f}\n")
            f.write(f"Link Lengths: L1={L1}, L2={L2}\n")

        print("Results saved successfully!")

    elif choice == '3':
        # Test with custom (x, y)
        if 'w1' not in locals():
            print("Please train the network first (Option 1)")
            continue

        print("\n--- Test Inverse Kinematics ---")
        x_test = float(input("Enter desired X position: "))
        y_test = float(input("Enter desired Y position: "))

        X_test = np.array([[x_test, y_test]])

        # Forward pass
        z1 = X_test @ w1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ w2 + b2
        a2 = sigmoid(z2)

        # Denormalize to get angles in radians, then degrees
        theta_pred = (a2 * 2 * np.pi) - np.pi
        theta1_deg = np.rad2deg(theta_pred[0, 0])
        theta2_deg = np.rad2deg(theta_pred[0, 1])

        print(f"\nPredicted Joint Angles:")
        print(f"θ₁ = {theta1_deg:.2f}°")
        print(f"θ₂ = {theta2_deg:.2f}°")

    elif choice == '4':
        print(f"\nCheck folder: {output_dir} for saved plots and results.")

    else:
        print("Invalid choice!")

    input("\nPress Enter to continue...")