def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.809 (position and value alone 0.550; with avg too, 0.838)
    # at the other tokens alone 0.870 (floor 0.664); at the readout token alone 0.852 (floor 0.693)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.67→0.87): OV 0 0.30→0.75, MLP 1 0.67→0.87, MLP 0 0.56→0.72
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 11% of attention's margin)
    # the answer's logit margin, 1.8: +1.1 from layer 1's attention, +1.4 from its MLP, -0.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 2.6, 1: -4.6, 2: 3.7, 3: 3, 4: -4.6, 5: -0.13}[j] + {0: 0.69, 1: -0.53, 2: 0.016, 3: -0.56, 4: -0.53, 5: 0}[j] * x[j] + {0: -0.57, 1: -0.21, 2: 0.12, 3: 0.074}[min(above[j], 3)] * x[j] + {(0, 0): 2.9, (0, 1): -0.17, (0, 2): -0.19, (0, 3): 0.27, (1, 0): 0.58, (1, 1): 6, (1, 2): 0.58, (1, 3): 1, (2, 0): -0.69, (2, 1): -0.99, (2, 2): 2.2, (2, 3): -0.27, (3, 0): -1, (3, 1): -1.7, (3, 2): -0.91, (3, 3): -0.43}[(min(above[j], 3), min(above[n - 1], 3))])
