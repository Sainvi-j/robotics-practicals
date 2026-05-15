import numpy as np
import matplotlib.pyplot as plt
import os

# Create output folder
output_dir = "practical_7_outputs"
os.makedirs(output_dir, exist_ok=True)

# ====================== BACKPROPAGATION FUNCTIONS ======================
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_deriv(a):
    return a * (1 - a)

# ====================== MAIN MENU ======================
print("="*70)
print("          PRACTICAL 7: BACKPROPAGATION TECHNIQUE")
print("="*70)

# Default network parameters
hidden_size = 4
learning_rate = 0.1
epochs = 10000

while True:
    print("\n" + "="*60)
    print("                        MENU")
    print("="*60)
    print("1. Train Neural Network with Backpropagation")
    print("2. Change Training Parameters")
    print("3. View Last Training Plot")
    print("4. Exit")
    print("="*60)

    choice = input("\nEnter your choice (1-4): ").strip()

    if choice == '4':
        print("\nExiting Practical 7. Good luck with your submission!")
        break

    elif choice == '2':
        print("\n--- Change Training Parameters ---")
        hidden_size = int(input(f"Enter number of hidden neurons [current: {hidden_size}]: ") or hidden_size)
        learning_rate = float(input(f"Enter learning rate [current: {learning_rate}]: ") or learning_rate)
        epochs = int(input(f"Enter number of epochs [current: {epochs}]: ") or epochs)
        print(f"Parameters updated → Hidden: {hidden_size}, LR: {learning_rate}, Epochs: {epochs}")
        continue

    elif choice == '1':
        # XOR Dataset
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])

        print("\nTraining Neural Network on XOR Problem...")
        print("Dataset:")
        for i in range(4):
            print(f"Input: {X[i]} → Target: {y[i][0]}")

        # Initialize weights
        np.random.seed(42)
        input_size = 2
        output_size = 1

        w1 = np.random.randn(input_size, hidden_size) * 0.5
        b1 = np.zeros((1, hidden_size))
        w2 = np.random.randn(hidden_size, output_size) * 0.5
        b2 = np.zeros((1, output_size))

        losses = []

        # Training Loop
        for epoch in range(epochs):
            # Forward Pass
            z1 = X @ w1 + b1
            a1 = sigmoid(z1)
            z2 = a1 @ w2 + b2
            a2 = sigmoid(z2)

            # Loss
            error = y - a2
            loss = np.mean(np.abs(error))
            losses.append(loss)

            # Backward Pass
            delta2 = error * sigmoid_deriv(a2)
            delta1 = (delta2 @ w2.T) * sigmoid_deriv(a1)

            # Update weights
            w2 -= learning_rate * (a1.T @ delta2)
            b2 -= learning_rate * np.sum(delta2, axis=0, keepdims=True)
            w1 -= learning_rate * (X.T @ delta1)
            b1 -= learning_rate * np.sum(delta1, axis=0, keepdims=True)

            if epoch % 2000 == 0:
                print(f"Epoch {epoch:5d} | Loss = {loss:.6f}")

        print(f"\nTraining Completed! Final Loss = {loss:.6f}")

        # Final Predictions
        print("\n" + "="*50)
        print("                 FINAL PREDICTIONS")
        print("="*50)
        z1 = X @ w1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ w2 + b2
        predictions = sigmoid(z2)

        for i in range(4):
            print(f"Input {X[i]} → Predicted: {predictions[i][0]:.4f}  (Target: {y[i][0]})")

        # Plot Loss Curve
        plt.figure(figsize=(9, 6))
        plt.plot(losses[::50])   # Plot every 50th point for smoothness
        plt.xlabel('Epochs (sampled)', fontsize=12)
        plt.ylabel('Mean Absolute Error (Loss)', fontsize=12)
        plt.title(f'Backpropagation Training Loss\nHidden Neurons: {hidden_size} | Learning Rate: {learning_rate}', fontsize=13)
        plt.grid(True, alpha=0.3)

        # Save plot
        plot_filename = f"backprop_hidden{hidden_size}_lr{learning_rate}.png"
        save_path = os.path.join(output_dir, plot_filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nLoss plot saved as: {save_path}")
        plt.show()

        # Save final weights and results
        try:
            with open(os.path.join(output_dir, "backprop_results.txt"), "a", encoding="utf-8") as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"Hidden Neurons: {hidden_size} | Learning Rate: {learning_rate} | Epochs: {epochs}\n")
                f.write(f"Final Loss: {loss:.6f}\n\n")
                f.write("Final Predictions:\n")
                for i in range(4):
                    f.write(f"Input {X[i]} → Predicted: {predictions[i][0]:.4f} (Target: {y[i][0]})\n")
            print("Results saved to backprop_results.txt")
        except:
            print("Note: Text file save skipped due to encoding.")

    elif choice == '3':
        print(f"\nAll outputs are saved in folder: {output_dir}")
        print("Check inside for loss plots and results.txt")

    else:
        print("Invalid choice! Please select 1 to 4.")

    input("\nPress Enter to continue...")