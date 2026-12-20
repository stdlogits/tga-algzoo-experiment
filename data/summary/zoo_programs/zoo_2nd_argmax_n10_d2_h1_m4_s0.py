def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.757 (position and value alone 0.632; with top_other too, 0.840)
    # at the other tokens alone 0.861 (floor 0.786); at the readout token alone 0.855 (floor 0.780)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.89): OV 1 0.57→0.82, MLP 2 0.61→0.80, MLP 1 0.76→0.93, MLP 0 0.72→0.86, OV 0 0.74→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.13 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 1.0: +0.6 from layer 1's attention, -0.0 from its MLP, +0.4 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 5.9, 1: 3, 2: 3.2, 3: 3, 4: -3.7, 5: -3.7, 6: -3.7, 7: -3.7, 8: -3.7, 9: 3.5}[j] + {0: -0.35, 1: -0.87, 2: 1.5, 3: -0.87, 4: -0.69, 5: -0.68, 6: -0.69, 7: -0.66, 8: -0.69, 9: 1.3}[j] * x[j] + {0: 1.7, 1: 2.2, 2: 0.32, 3: -0.59, 4: -0.82, 5: -0.79, 6: -0.75}[min(above[j], 6)] + {0: -1.4, 1: -0.41, 2: 0, 3: -0.26, 4: -0.18, 5: 0.077, 6: 0.36}[min(above[j], 6)] * x[j])
