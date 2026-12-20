def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.743 (position and value alone 0.519; with top_other too, 0.761)
    # at the other tokens alone 0.796 (floor 0.604); at the readout token alone 0.876 (floor 0.786)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.91): OV 1 0.40→0.73, MLP 1 0.66→0.87, MLP 0 0.73→0.86, MLP 3 0.82→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 44% of attention's margin)
    # the answer's logit margin, 1.1: +0.7 from layer 1's attention, +0.1 from its MLP, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: 0.044 * (x[j] > x[n - 1]) + {0: 3.5, 1: -0.8, 2: -0.12, 3: 2.3, 4: -4.8, 5: 3.4, 6: -4.8, 7: 1.3}[j] + {0: -0.47, 1: 0.17, 2: 0.26}[min(above[j], 2)] * x[j] + {(0, 0): 2, (0, 1): 0.15, (0, 2): 0.42, (1, 0): 0.51, (1, 1): 4.2, (1, 2): 0.56, (2, 0): -0.46, (2, 1): -0.79, (2, 2): -0.34}[(min(above[j], 2), min(above[n - 1], 2))])
