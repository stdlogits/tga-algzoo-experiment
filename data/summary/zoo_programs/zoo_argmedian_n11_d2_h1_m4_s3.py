def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.726 (position and value alone 0.542; with avg too, 0.758)
    # at the other tokens alone 0.731 (floor 0.536); at the readout token alone 0.880 (floor 0.775)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.65→0.86): OV 0 0.03→0.48, OV 1 0.19→0.62, MLP 1 0.57→0.85, MLP 0 0.66→0.89, MLP 3 0.74→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.11 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 0.9: +0.4 from layer 1's attention, +1.3 from its MLP, -0.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 4, 1: -3.8, 2: -3.8, 3: -3.8, 4: 1.3, 5: 5.7, 6: -3.8, 7: -3.8, 8: 4.4, 9: -0.66, 10: 4.1}[j] + {0: -0.43, 1: -0.44, 2: -0.35, 3: -0.26, 4: 0.39, 5: 1.8, 6: -0.23}[min(above[j], 6)])
