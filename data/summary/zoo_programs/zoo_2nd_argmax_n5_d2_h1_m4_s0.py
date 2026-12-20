def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.98 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.703 (position and value alone 0.569; with avg too, 0.746)
    # at the other tokens alone 0.697 (floor 0.561); at the readout token alone 0.832 (floor 0.714)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.93): OV 0 0.48→0.71, OV 1 0.71→0.82
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.32 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 2.2: +0.8 from layer 1's attention, +0.9 from its MLP, +0.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 1.9, 1: 1.7, 2: 1.8, 3: -5.6, 4: 0.23}[j] + {(0, 0): 0.59, (0, 1): -0.086, (0, 2): -0.18, (1, 0): 0.72, (1, 1): 4, (1, 2): 0.9, (2, 0): -0.48, (2, 1): -1.4, (2, 2): -0.33}[(min(above[j], 2), min(above[n - 1], 2))])
