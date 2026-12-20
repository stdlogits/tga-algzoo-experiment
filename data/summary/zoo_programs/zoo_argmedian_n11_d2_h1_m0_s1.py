def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.79 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.724 (position and value alone 0.680; with avg too, 0.822)
    # at the other tokens alone 0.919 (floor 0.885); at the readout token alone 0.717 (floor 0.637)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.94→0.95): OV 1 0.41→0.55
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.09 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 22% of attention's margin)
    # the answer's logit margin, 0.5: +0.4 from layer 1's attention, +0.1 from the readout token's own residual
    return max(range(n), key=lambda j: 0.074 * x[j] ** 2 + 0.099 * (x[j] > x[n - 1]) + {0: 5.5, 1: -3.1, 2: -3.1, 3: -3.1, 4: 4.8, 5: -3.1, 6: -3.1, 7: -3.1, 8: 5.8, 9: -3.1, 10: 5.6}[j] + {0: -0.69, 1: -0.52, 2: -0.42, 3: 0.046, 4: 0.54, 5: 0.69, 6: 0.61, 7: -0.089}[min(above[j], 7)] + {0: -0.029, 1: -0.039, 2: -0.012, 3: -0.38, 4: -0.31, 5: 0.13, 6: 0.52, 7: 0.4}[min(above[j], 7)] * x[j])
