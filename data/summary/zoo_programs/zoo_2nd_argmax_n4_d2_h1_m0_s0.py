def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.28 of max)
    # layer 0 passes on top_at: sufficiency 0.544 (position and value alone 0.418; with partner_max too, 0.880)
    # at the other tokens alone 0.704 (floor 0.558); at the readout token alone 0.673 (floor 0.556)
    # units that carry it (R² from position and value → with top_at; all of layer 0's units 0.77→0.86): OV 0 0.29→0.59
    top_at = [0] * n
    for i in range(n):
        top_at[i] = max(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.20 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 3.0: +1.6 from layer 1's attention, +1.5 from the readout token's own residual
    return max(range(n), key=lambda j: 1.7 * (x[j] > x[n - 1]) + {0: -0.25, 1: -0.53, 2: -0.077, 3: 0.86}[j] + {0: 0.91, 1: 0.32}[int(top_at[j] == j)] * x[j] + {(0, 0): 0.71, (0, 1): 0.76, (1, 0): -1.1, (1, 1): -2}[(int(top_at[j] == j), int(top_at[n - 1] == n - 1))])
