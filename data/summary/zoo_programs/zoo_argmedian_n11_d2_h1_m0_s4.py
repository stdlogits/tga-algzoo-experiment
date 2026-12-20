def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 1.00 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.613 (position and value alone 0.467; with avg too, 0.656)
    # at the other tokens alone 0.673 (floor 0.519); at the readout token alone 0.823 (floor 0.709)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.19→0.49): OV 1 0.15→0.51, OV 0 0.24→0.55
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.09 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 0.3: +0.1 from layer 1's attention, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: 0.11 * (x[j] > x[n - 1]) + {0: -4.1, 1: -4.1, 2: -4.1, 3: 4.5, 4: 3.9, 5: 2.3, 6: 1.9, 7: 4.1, 8: -4.1, 9: -4.1, 10: 3.8}[j] + {0: -0.58, 1: -0.48, 2: -0.29, 3: -0.073, 4: 0.51, 5: 0.99, 6: 0.27, 7: -0.13}[min(above[j], 7)] + {0: 0.052, 1: 0.063, 2: -0.025, 3: -0.16, 4: -0.51, 5: -0.044, 6: 0.08, 7: 0.2}[min(above[j], 7)] * x[j])
