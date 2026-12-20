def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.849 (position and value alone 0.656; with top_other too, 0.885)
    # at the other tokens alone 0.917 (floor 0.760); at the readout token alone 0.912 (floor 0.841)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.83→0.90): OV 1 0.78→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 26% of attention's margin)
    return max(range(n), key=lambda j: {0: 4.5, 1: -3.8, 2: 5.2, 3: -3.8, 4: 2.6, 5: -3.8, 6: -3.7, 7: 2.7}[j] + {(0, 0): 3.3, (0, 1): -0.13, (0, 2): -0.13, (1, 0): -0.07, (1, 1): 4.6, (1, 2): 1.3, (2, 0): -0.58, (2, 1): -0.8, (2, 2): -0.4}[(min(above[j], 2), min(above[n - 1], 2))])
