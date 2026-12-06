import numpy as np
from ann import sigmoid, sigmoid_derivative

x = np.array([[1.0, 0.0]])
y = np.array([[1.0]])
lr = 0.5

w1 = np.array([[0.15, 0.25], [0.20, 0.30]])
b1 = np.array([[0.35, 0.35]])
w2 = np.array([[0.40], [0.45]])
b2 = np.array([[0.60]])

for it in (1, 2):
    print(f"===== Iteration {it} =====")
    z1 = x @ w1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ w2 + b2
    a2 = sigmoid(z2)
    loss = 0.5 * (y - a2) ** 2
    print("z1 =", z1.round(4), " a1 =", a1.round(4))
    print("z2 =", z2.round(4), " a2 =", a2.round(4))
    print("loss =", loss.round(6))

    d2 = (a2 - y) * sigmoid_derivative(a2)
    d1 = (d2 @ w2.T) * sigmoid_derivative(a1)
    print("delta2 =", d2.round(6), " delta1 =", d1.round(6))

    gw2 = a1.T @ d2
    gw1 = x.T @ d1
    print("grad w2 =", gw2.round(6).T, " grad b2 =", d2.round(6))
    print("grad w1 =", gw1.round(6), " grad b1 =", d1.round(6))

    w2 = w2 - lr * gw2
    b2 = b2 - lr * d2
    w1 = w1 - lr * gw1
    b1 = b1 - lr * d1
    print("new w2 =", w2.round(4).T, " new b2 =", b2.round(4))
    print("new w1 =", w1.round(4).tolist(), " new b1 =", b1.round(4))
    print()
