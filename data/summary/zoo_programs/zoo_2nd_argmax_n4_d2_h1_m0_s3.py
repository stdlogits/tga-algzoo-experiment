def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.70 of max)
    # layer 0 passes on above: sufficiency 0.722 (position and value alone 0.534; with avg_above too, 0.737)
    # at the other tokens alone 0.802 (floor 0.652); at the readout token alone 0.771 (floor 0.633)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.44→0.61): OV 1 0.30→0.53
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.24 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 28% of attention's margin)
    return max(range(n), key=lambda j: {0: 1.2, 1: 0.53, 2: -1.8, 3: 0.067}[j] + {0: -0.043, 1: 0.087, 2: -0.76, 3: -0.73}[j] * x[j] + {(0, 0): 0.52, (0, 1): -0.89, (0, 2): -0.17, (0, 3): 0.27, (1, 0): 0.96, (1, 1): 3.2, (1, 2): 1.3, (1, 3): 1.8, (2, 0): -0.49, (2, 1): -0.46, (2, 2): -0.42, (2, 3): 0.96, (3, 0): -0.98, (3, 1): -1.9, (3, 2): -0.67, (3, 3): -3}[(above[j], above[n - 1])])
