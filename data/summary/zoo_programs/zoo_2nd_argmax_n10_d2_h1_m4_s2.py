def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.769 (position and value alone 0.455)
    # at the other tokens alone 0.799 (floor 0.539); at the readout token alone 0.897 (floor 0.798)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.92→0.95): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.20 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 0.9: +0.2 from layer 1's attention, -1.0 from its MLP, +1.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.4, 1: -4.4, 2: 4.3, 3: -1.5, 4: 4.1, 5: 0.25, 6: -4.4, 7: 2.8, 8: 1.8, 9: 1.4}[j] + {(0, 0): 2.1, (0, 1): -0.029, (0, 2): -0.05, (1, 0): 0.9, (1, 1): 5.6, (1, 2): 0.84, (2, 0): -0.4, (2, 1): -0.76, (2, 2): -0.25}[(min(above[j], 2), min(above[n - 1], 2))])
