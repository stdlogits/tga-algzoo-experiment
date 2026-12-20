def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.69 of max)
    # layer 0 passes on avg: sufficiency 0.708 (position and value alone 0.601; with partner_mean too, 0.819)
    # at the other tokens alone 0.781 (floor 0.643); at the readout token alone 0.849 (floor 0.829)
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.89→0.94): OV 0 0.80→0.92
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout attention: 0.38 of its weight on the chosen token
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 0.4: -8.9 from layer 1's attention, +9.4 from the readout token's own residual
    return max(range(n), key=lambda j: -1.2 * x[j] ** 2 + {0: 2.9, 1: 3.5, 2: -4.7, 3: -4.7, 4: 3.1}[j] + {0: -0.037, 1: 0.23, 2: 0, 3: 0.036, 4: 0.18}[j] * x[j] + 2.1 * x[j] * avg[j])
