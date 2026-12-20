def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.730 (position and value alone 0.645; with top_other too, 0.781)
    # at the other tokens alone 0.801 (floor 0.693); at the readout token alone 0.821 (floor 0.739)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.88): OV 1 0.72→0.84
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.15 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    return max(range(n), key=lambda j: {0: 4.3, 1: -4.3, 2: 3.5, 3: -4.3, 4: 2.2, 5: -1.4}[j] + {0: -0.36, 1: 0.22, 2: 0.91, 3: 0.14, 4: -0.062}[min(above[j], 4)] * x[j] + {(0, 0): 5.2, (0, 1): 0.095, (0, 2): -0.36, (0, 3): -0.086, (0, 4): 0.4, (1, 0): 0.085, (1, 1): 6.4, (1, 2): 0.26, (1, 3): 0.64, (1, 4): 1.1, (2, 0): -1.1, (2, 1): -0.95, (2, 2): 4.2, (2, 3): -0.46, (2, 4): 0.13, (3, 0): -1.4, (3, 1): -1.8, (3, 2): -1.3, (3, 3): 2.1, (3, 4): -0.47, (4, 0): -1.5, (4, 1): -2, (4, 2): -1.4, (4, 3): -1.1, (4, 4): -0.59}[(min(above[j], 4), min(above[n - 1], 4))])
