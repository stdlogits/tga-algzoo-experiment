def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.788 (position and value alone 0.620; with avg_above too, 0.821)
    # at the other tokens alone 0.830 (floor 0.680); at the readout token alone 0.890 (floor 0.853)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.70→0.77): OV 0 0.13→0.40
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.18 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 0.9: +0.6 from layer 1's attention, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -3.6, 1: 5.1, 2: 5.1, 3: 3.1, 4: 2.2, 5: -3.6, 6: -3.6, 7: -3.6, 8: -3.6, 9: 2.4}[j] + {0: -0.37, 1: 0.15, 2: 0.12, 3: -0.14, 4: -0.15, 5: -0.36, 6: -0.37, 7: -0.34, 8: -0.37, 9: 2.4}[j] * x[j] + {(0, 0): 1.6, (0, 1): 0.37, (0, 2): 0, (0, 3): -0.048, (1, 0): 0.8, (1, 1): 3.2, (1, 2): 0.77, (1, 3): 0.98, (2, 0): 0.55, (2, 1): -0.11, (2, 2): 1.6, (2, 3): 0.013, (3, 0): -0.45, (3, 1): -0.52, (3, 2): -0.37, (3, 3): -0.25}[(min(above[j], 3), min(above[n - 1], 3))])
