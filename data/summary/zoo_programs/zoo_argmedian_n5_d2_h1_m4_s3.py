def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on above: sufficiency 0.856 (position and value alone 0.481)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.68→0.89): OV 0 0.26→0.74, OV 1 0.38→0.78, MLP 2 0.68→0.90, MLP 1 0.69→0.89, MLP 3 0.63→0.80
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 52% of attention's margin)
    # the answer's logit margin, 2.4: +1.6 from layer 1's attention, +1.0 from its MLP, -0.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.3, 1: 1.8, 2: -0.64, 3: -6.3, 4: 1.8}[j] + {0: -0.88, 1: -0.32, 2: 2.4, 3: -0.29, 4: -0.89}[above[j]])
