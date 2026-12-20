def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.95 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.647 (position and value alone 0.432; with avg too, 0.685)
    # at the other tokens alone 0.680 (floor 0.491); at the readout token alone 0.869 (floor 0.804)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.83→0.94): MLP 2 0.78→0.94, MLP 1 0.79→0.94, MLP 3 0.81→0.95, OV 0 0.79→0.92, OV 1 0.82→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.22 of its weight on the chosen token
    # the answer's logit margin, 0.7: -0.2 from layer 1's attention, -0.7 from its MLP, +1.6 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.2, 1: 3.4, 2: 3.7, 3: 2.4, 4: 3.1, 5: -4.2, 6: -4.2, 7: -4.2, 8: 4.7, 9: -4.2, 10: 3.6}[j] + {0: -0.33, 1: -0.34, 2: -0.33, 3: -0.3, 4: 0.43, 5: 1.3, 6: -0.13}[min(above[j], 6)])
