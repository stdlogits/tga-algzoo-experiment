def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.810 (position and value alone 0.489; with avg too, 0.824)
    # at the other tokens alone 0.829 (floor 0.553); at the readout token alone 0.903 (floor 0.782)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.76→0.91): OV 1 0.09→0.60, MLP 1 0.75→0.92, MLP 3 0.77→0.94, MLP 2 0.77→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.20 of its weight on the chosen token
    # the answer's logit margin, 1.6: -1.0 from layer 1's attention, +3.9 from its MLP, -1.3 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.8, 1: 1.7, 2: -4.8, 3: 3.4, 4: 3.3, 5: 1.3}[j] + {(0, 0): 0.67, (0, 1): -0.34, (0, 2): -0.24, (1, 0): 1, (1, 1): 4.5, (1, 2): 1, (2, 0): -0.46, (2, 1): -1.1, (2, 2): -0.32}[(min(above[j], 2), min(above[n - 1], 2))])
