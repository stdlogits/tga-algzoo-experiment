def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.680 (position and value alone 0.474; with avg too, 0.732)
    # at the other tokens alone 0.704 (floor 0.483); at the readout token alone 0.884 (floor 0.751)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.75→0.93): OV 0 0.22→0.69, MLP 2 0.74→0.93, MLP 0 0.80→0.95, MLP 3 0.79→0.94, OV 1 0.72→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.09 of its weight on the chosen token
    # the answer's logit margin, 0.7: -0.0 from layer 1's attention, +1.2 from its MLP, -0.4 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -3.6, 1: 3.9, 2: 2.8, 3: -3.6, 4: -3.6, 5: 5.4, 6: -3.6, 7: -3.6, 8: -3.6, 9: 5.3, 10: 4.4}[j] + {0: -0.36, 1: -0.38, 2: -0.39, 3: -0.22, 4: 0.32, 5: 1.5, 6: 0.45, 7: -0.35}[min(above[j], 7)])
