import numpy as np
import matplotlib.pyplot as plt

# Step 1: Activation Functions (Sigmoid + Derivative)
def sigmoid(z):
    """Sigmoid: σ(z) = 1 / (1 + e^{-z})"""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # Clip to avoid overflow

def sigmoid_deriv(a):
    """Derivative: σ'(a) = a * (1 - a)"""
    return a * (1 - a)

# Step 2: Dataset (XOR - Non-linear classification)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Inputs (4 samples, 2 features)
y = np.array([[0], [1], [1], [0]])              # Targets (4x1)

print("=== XOR Dataset ===")
print("Inputs X:\n", X)
print("Targets y:\n", y)
print()

# Step 3: Initialize Network (2 inputs → 4 hidden → 1 output)
np.random.seed(42)  # For reproducibility
input_size, hidden_size, output_size = 2, 4, 1
w1 = np.random.randn(input_size, hidden_size) * 0.5   # Input to hidden weights
b1 = np.zeros((1, hidden_size))                       # Hidden biases
w2 = np.random.randn(hidden_size, output_size) * 0.5  # Hidden to output weights
b2 = np.zeros((1, output_size))                       # Output biases

learning_rate = 0.1
epochs = 10000
losses = []  # To track training progress

print("=== Network Initialization ===")
print("w1 shape:", w1.shape, " (initial sample:\n", w1)
print("w2 shape:", w2.shape)
print()

# Step 4: Training Loop (Forward + Backward + Update)
for epoch in range(epochs):
    # Forward Pass
    z1 = X @ w1 + b1              # Linear: z_hidden
    a1 = sigmoid(z1)              # Activation: a_hidden
    z2 = a1 @ w2 + b2             # Linear: z_out
    a2 = sigmoid(z2)              # Activation: a_out (predictions)
    
    # Loss (Mean Absolute Error for simplicity)
    error = y - a2
    loss = np.mean(np.abs(error))
    losses.append(loss)
    
    # Backward Pass (Gradients)
    delta2 = error * sigmoid_deriv(a2)  # Output layer error
    delta1 = (delta2 @ w2.T) * sigmoid_deriv(a1)  # Hidden layer error (chain rule)
    
    # Weight Updates (Gradient Descent)
    w2 -= learning_rate * (a1.T @ delta2)    # ∂L/∂w2 = a1^T * delta2
    b2 -= learning_rate * np.sum(delta2, axis=0, keepdims=True)
    w1 -= learning_rate * (X.T @ delta1)     # ∂L/∂w1 = X^T * delta1
    b1 -= learning_rate * np.sum(delta1, axis=0, keepdims=True)
    
    # Print progress every 2000 epochs
    if epoch % 2000 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

print(f"\nFinal Loss: {loss:.4f}")

# Step 5: Test Predictions
# Forward pass on trained net
z1 = X @ w1 + b1
a1 = sigmoid(z1)
z2 = a1 @ w2 + b2
predictions = sigmoid(z2)

print("\n=== Final Predictions ===")
for i in range(len(X)):
    print(f"Input {X[i]} → Predicted: {predictions[i][0]:.4f} (Target: {y[i][0]})")

# Step 6: Plot Loss Curve (Visualize Convergence)
plt.figure(figsize=(8, 5))
plt.plot(losses[::100])  # Sample every 100 epochs for clarity
plt.xlabel('Epochs (sampled)')
plt.ylabel('Mean Absolute Error')
plt.title('Backpropagation Training: Loss Convergence on XOR')
plt.grid(True)
plt.savefig('backprop_loss.png')
plt.show()

# Saving
np.savetxt('final_w1.txt', w1, fmt='%.4f', header='w1 (input-hidden)')
np.savetxt('final_w2.txt', w2, fmt='%.4f', header='w2 (hidden-output)')
print("\nWeights saved: final_w1.txt, final_w2.txt")
print("Plot saved: backprop_loss.png")