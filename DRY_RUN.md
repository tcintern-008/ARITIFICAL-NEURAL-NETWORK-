# ANN Dry Run (Forward Pass + Backpropagation)

## Network
- Architecture: 2 inputs -> 2 hidden neurons -> 1 output
- Activation: sigmoid, sigma(z) = 1 / (1 + e^-z)
- Loss: E = 1/2 (target - output)^2
- Learning rate: 0.5

## Given values
| Item | Value |
|---|---|
| Input x1, x2 | 1, 0 |
| Target y | 1 |
| w1 (x1->h1, x1->h2) | 0.15, 0.25 |
| w1 (x2->h1, x2->h2) | 0.20, 0.30 |
| b1 (h1, h2) | 0.35, 0.35 |
| w2 (h1->out, h2->out) | 0.40, 0.45 |
| b2 | 0.60 |

---

## Iteration 1

### Step 1: Forward pass, hidden layer
```
z_h1 = x1*0.15 + x2*0.20 + 0.35 = 1*0.15 + 0*0.20 + 0.35 = 0.5000
z_h2 = x1*0.25 + x2*0.30 + 0.35 = 1*0.25 + 0*0.30 + 0.35 = 0.6000

a_h1 = sigmoid(0.5000) = 0.6225
a_h2 = sigmoid(0.6000) = 0.6457
```

### Step 2: Forward pass, output layer
```
z_out = a_h1*0.40 + a_h2*0.45 + 0.60
      = 0.6225*0.40 + 0.6457*0.45 + 0.60
      = 0.2490 + 0.2906 + 0.60 = 1.1395

a_out = sigmoid(1.1395) = 0.7576
```

### Step 3: Loss
```
E = 1/2 (1 - 0.7576)^2 = 0.0294
```

### Step 4: Backward pass, output delta
```
delta_out = (a_out - y) * a_out * (1 - a_out)
          = (0.7576 - 1) * 0.7576 * 0.2424
          = -0.0445
```

### Step 5: Backward pass, hidden deltas
```
delta_h1 = delta_out * w2(h1) * a_h1 * (1 - a_h1)
         = -0.0445 * 0.40 * 0.6225 * 0.3775 = -0.004185

delta_h2 = delta_out * w2(h2) * a_h2 * (1 - a_h2)
         = -0.0445 * 0.45 * 0.6457 * 0.3543 = -0.004583
```

### Step 6: Gradients
```
dE/dw2(h1) = delta_out * a_h1 = -0.0445 * 0.6225 = -0.02771
dE/dw2(h2) = delta_out * a_h2 = -0.0445 * 0.6457 = -0.02874
dE/db2     = delta_out        = -0.0445

dE/dw1(x1->h1) = delta_h1 * x1 = -0.004185 * 1 = -0.004185
dE/dw1(x1->h2) = delta_h2 * x1 = -0.004583 * 1 = -0.004583
dE/dw1(x2->h1) = delta_h1 * x2 = -0.004185 * 0 = 0
dE/dw1(x2->h2) = delta_h2 * x2 = -0.004583 * 0 = 0
dE/db1 = (-0.004185, -0.004583)
```

### Step 7: Weight update (new = old - 0.5 * gradient)
```
w2(h1) = 0.40 - 0.5*(-0.02771) = 0.4139
w2(h2) = 0.45 - 0.5*(-0.02874) = 0.4644
b2     = 0.60 - 0.5*(-0.0445)  = 0.6223

w1(x1->h1) = 0.15 - 0.5*(-0.004185) = 0.1521
w1(x1->h2) = 0.25 - 0.5*(-0.004583) = 0.2523
w1(x2->h1) = 0.20 (unchanged, x2 = 0)
w1(x2->h2) = 0.30 (unchanged, x2 = 0)
b1 = (0.3521, 0.3523)
```

---

## Iteration 2 (with updated weights)

| Quantity | Value |
|---|---|
| z_h1, z_h2 | 0.5042, 0.6046 |
| a_h1, a_h2 | 0.6234, 0.6467 |
| z_out | 1.1806 |
| a_out | 0.7651 |
| Loss | 0.0276 |
| delta_out | -0.04223 |
| delta_h1, delta_h2 | -0.004103, -0.004481 |
| New w2 | 0.4270, 0.4780 |
| New b2 | 0.6434 |
| New w1 (x1 row) | 0.1541, 0.2545 |

## Result
| Iteration | Output | Loss |
|---|---|---|
| 1 | 0.7576 | 0.0294 |
| 2 | 0.7651 | 0.0276 |

The output moves toward the target (1) and the loss decreases after every update, so the network is learning.
