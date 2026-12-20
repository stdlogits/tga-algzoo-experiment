def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.908 (position and value alone 0.545)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.74→0.91): OV 1 0.22→0.71, MLP 0 0.61→0.86, MLP 1 0.77→0.93, MLP 3 0.77→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.19 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 1.9: +0.2 from layer 1's attention, +1.9 from its MLP, -0.1 from the readout token's own residual
    return max(range(n), key=lambda j: -0.054 * x[j] ** 2 + 0.31 * (x[j] > x[n - 1]) + {0: 3.1, 1: 3.2, 2: -6.2, 3: -2.2, 4: 2.2}[j] + {0: -0.87, 1: 2.3, 2: -0.92}[min(above[j], 2)])
