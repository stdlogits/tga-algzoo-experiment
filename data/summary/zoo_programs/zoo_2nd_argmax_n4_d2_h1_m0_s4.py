def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.89 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.833 (position and value alone 0.580; with top_other too, 0.857)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.91): OV 1 0.57→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.27 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 2.7: +2.8 from layer 1's attention, -0.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 1.8, 1: -6.4, 2: 2.8, 3: 1.9}[j] + {0: -0.76, 1: 1.9, 2: -0.86}[min(above[j], 2)])
