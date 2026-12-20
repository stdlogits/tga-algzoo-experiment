def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.843 (position and value alone 0.744; with avg too, 0.888)
    # at the other tokens alone 0.897 (floor 0.746); at the readout token alone 0.834 (floor 0.699)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.59→0.87): OV 1 0.28→0.72, OV 0 0.32→0.72, MLP 3 0.50→0.84, MLP 2 0.68→0.93, MLP 0 0.73→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.09 of its weight on the chosen token
    # the answer's logit margin, 0.5: -0.1 from layer 1's attention, +0.7 from its MLP, -0.1 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -2.4, 1: -2.4, 2: -2.4, 3: -2.4, 4: 7.4, 5: -2.4, 6: -2.4, 7: 6.2, 8: -2.4, 9: -2.4, 10: 5.5}[j])
