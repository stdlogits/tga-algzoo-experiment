def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.97 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.721 (position and value alone 0.447; with avg too, 0.790)
    # at the other tokens alone 0.822 (floor 0.574); at the readout token alone 0.814 (floor 0.674)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.96): OV 0 0.45→0.79, OV 1 0.70→0.87, MLP 3 0.79→0.94, MLP 0 0.76→0.90
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 53% of attention's margin)
    # the answer's logit margin, 1.5: +0.2 from layer 1's attention, +1.9 from its MLP, -0.5 from the readout token's own residual
    return max(range(n), key=lambda j: -0.039 * x[j] + {0: 0.91, 1: -5.2, 2: 2, 3: 2.3, 4: 1.8, 5: -1.8}[j] + {0: -0.065, 1: -0.61, 2: 0.22, 3: 0.097, 4: -0.055, 5: 0.19}[j] * x[j] + {0: 0.15, 1: 0.72, 2: 0, 3: -0.48}[min(above[j], 3)] + {0: -0.27, 1: 0.067, 2: 0.28, 3: 0.058}[min(above[j], 3)] * x[j] + {(0, 0): 2.1, (0, 1): -0.8, (0, 2): -0.61, (0, 3): 0.011, (1, 0): -0.61, (1, 1): 5.1, (1, 2): -0.62, (1, 3): -0.1, (2, 0): -0.59, (2, 1): -1.3, (2, 2): 2.6, (2, 3): -0.2, (3, 0): -0.33, (3, 1): -1.1, (3, 2): -0.47, (3, 3): 0.12}[(min(above[j], 3), min(above[n - 1], 3))])
