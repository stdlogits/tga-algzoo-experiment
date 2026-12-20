def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on avg_below: sufficiency 0.304 (position and value alone 0.269; with x_plus2 too, 0.392)
    # at the other tokens alone 0.585 (floor 0.554); at the readout token alone 0.417 (floor 0.394)
    # units that carry it (R² from position and value → with avg_below; all of layer 0's units 0.48→0.52): OV 1 0.38→0.48
    avg_below = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if x[k] < x[i]]
        avg_below[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout attention: 0.16 of its weight on the chosen token
    # the answer's logit margin, -0.1: -0.5 from layer 1's attention, +0.5 from the readout token's own residual
    return max(range(n), key=lambda j: -0.19 * x[j] ** 2 + {0: 2.4, 1: -5.1, 2: 1.9, 3: 3.2, 4: -5.1, 5: 1.7, 6: 1.1}[j] + {0: -0.46, 1: -0.29, 2: -0.39, 3: -0.4, 4: -0.29, 5: -0.5, 6: -0.13}[j] * x[j] + 0.74 * (x[j] > avg_below[j]) + -0.23 * x[j] * avg_below[j] + 0.3 * (x[j] > avg_below[n - 1]))
