import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(a):
    return a * (1.0 - a)


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.5, seed=42):
        rng = np.random.default_rng(seed)
        self.lr = learning_rate
        self.w1 = rng.uniform(-1, 1, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = rng.uniform(-1, 1, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    def forward(self, x):
        self.z1 = x @ self.w1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.w2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, x, y):
        error = self.a2 - y
        delta2 = error * sigmoid_derivative(self.a2)
        delta1 = (delta2 @ self.w2.T) * sigmoid_derivative(self.a1)

        self.w2 -= self.lr * (self.a1.T @ delta2)
        self.b2 -= self.lr * delta2.sum(axis=0, keepdims=True)
        self.w1 -= self.lr * (x.T @ delta1)
        self.b1 -= self.lr * delta1.sum(axis=0, keepdims=True)

    def train(self, x, y, epochs=10000, log_every=1000):
        for epoch in range(1, epochs + 1):
            output = self.forward(x)
            self.backward(x, y)
            if epoch % log_every == 0:
                loss = np.mean((y - output) ** 2)
                print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")

    def predict(self, x):
        return self.forward(x)


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    Y = np.array([[0], [1], [1], [0]], dtype=float)

    net = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
    net.train(X, Y, epochs=10000)

    print("\nPredictions:")
    for inputs, pred in zip(X, net.predict(X)):
        print(f"{inputs.astype(int)} -> {pred[0]:.4f} ({int(pred[0] > 0.5)})")
