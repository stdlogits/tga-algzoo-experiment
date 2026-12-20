def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.836 (position and value alone 0.721; with avg too, 0.912)
    # at the other tokens alone 0.890 (floor 0.695); at the readout token alone 0.850 (floor 0.629)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.60→0.72): OV 0 0.29→0.72, MLP 2 0.64→0.84, MLP 3 0.57→0.70, MLP 0 0.53→0.63
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.21 of its weight on the chosen token
    # the answer's logit margin, 2.2: -0.7 from layer 1's attention, +3.8 from its MLP, -0.8 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.7, 1: 3.4, 2: 3.4, 3: -4.7, 4: 2.7}[j] + {0: -0.36, 1: -0.24, 2: 1.1, 3: -0.33}[min(above[j], 3)])
