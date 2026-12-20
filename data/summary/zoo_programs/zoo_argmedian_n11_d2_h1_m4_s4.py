def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 8): sufficiency 0.613 (position and value alone 0.398; with avg too, 0.681)
    # at the other tokens alone 0.703 (floor 0.521); at the readout token alone 0.815 (floor 0.686)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.90): OV 1 0.53→0.80, MLP 2 0.71→0.92, OV 0 0.72→0.88, MLP 1 0.81→0.91, MLP 3 0.82→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; its value votes for its own position (84% of attention's margin)
    # the answer's logit margin, 0.6: +0.3 from layer 1's attention, +0.5 from its MLP, -0.3 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.7, 1: -4.2, 2: 3.8, 3: 1.5, 4: 4.3, 5: 3.6, 6: -4.2, 7: -4.1, 8: -4.2, 9: -4.1, 10: 3.8}[j] + {0: -0.35, 1: -0.36, 2: -0.31, 3: -0.036, 4: 0.47, 5: 1.1, 6: 0.55, 7: -0.13, 8: -0.37}[min(above[j], 8)])
