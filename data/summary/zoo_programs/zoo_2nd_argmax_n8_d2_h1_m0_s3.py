def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.792 (position and value alone 0.619; with top_other too, 0.825)
    # at the other tokens alone 0.837 (floor 0.662); at the readout token alone 0.892 (floor 0.823)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.73→0.87): OV 0 0.70→0.85, OV 1 0.75→0.89
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.21 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 32% of attention's margin)
    # the answer's logit margin, 1.2: +1.4 from layer 1's attention, -0.2 from the readout token's own residual
    return max(range(n), key=lambda j: -0.051 * x[j] ** 2 + 0.36 * (x[j] > x[n - 1]) + {0: 1.7, 1: -4.4, 2: -4.4, 3: 3.5, 4: -4.4, 5: 4.3, 6: 1.7, 7: 2.2}[j] + {0: -0.03, 1: 0.65, 2: -0.36}[min(above[j], 2)] + {(0, 0): 1.6, (0, 1): -0.61, (0, 2): -0.22, (1, 0): 0.022, (1, 1): 3.6, (1, 2): 0.19, (2, 0): -0.3, (2, 1): -0.54, (2, 2): 0.012}[(min(above[j], 2), min(above[n - 1], 2))])
