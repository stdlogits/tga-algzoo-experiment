def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.487 (position and value alone 0.356; with avg too, 0.522)
    # at the other tokens alone 0.903 (floor 0.852); at the readout token alone 0.530 (floor 0.422)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.53→0.71): OV 0 0.35→0.66
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.08 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 2% of attention's margin)
    # the answer's logit margin, 0.4: +1.2 from layer 1's attention, -0.8 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.7, 1: -4.2, 2: -4.2, 3: 1.7, 4: -4.1, 5: 3.5, 6: 3.3, 7: -4.1, 8: 4.4, 9: -4.1, 10: 4.1}[j] + {0: -0.71, 1: -0.46, 2: -0.26, 3: 0.075, 4: 0.56, 5: 0.65, 6: 0.58, 7: -0.16}[min(above[j], 7)] + {0: -0.05, 1: -0.25, 2: -0.41, 3: -0.65, 4: -0.67, 5: 0.06, 6: 0.73, 7: 0.42}[min(above[j], 7)] * x[j])
