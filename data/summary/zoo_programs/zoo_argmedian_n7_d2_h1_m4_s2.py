def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.98 of max)
    # layer 0 passes on above: sufficiency 0.832 (position and value alone 0.544; with avg too, 0.843)
    # at the other tokens alone 0.846 (floor 0.542); at the readout token alone 0.924 (floor 0.802)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.90): OV 1 0.33→0.70, OV 0 0.34→0.70, MLP 3 0.39→0.72, MLP 2 0.70→0.90, MLP 1 0.74→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.15 of its weight on the chosen token
    # the answer's logit margin, 1.4: -0.4 from layer 1's attention, +1.4 from its MLP, +0.4 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.6, 1: -4.9, 2: 4.4, 3: -4.9, 4: 1.1, 5: -2.4, 6: 3.1}[j] + {0: -0.65, 1: -0.59, 2: 0.22, 3: 2, 4: 0.19, 5: -0.51, 6: -0.7}[above[j]] + {0: 0, 1: 0, 2: -0.37, 3: 0.17, 4: 0.58, 5: 0.15, 6: 0}[above[j]] * x[j])
