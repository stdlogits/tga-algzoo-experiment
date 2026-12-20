def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (every token puts 0.37 of its weight on the largest value, 3.7× uniform, whatever its own rank, entropy 0.76 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.346 (position and value alone 0.360; with avg too, 0.383)
    # at the other tokens alone 0.817 (floor 0.701); at the readout token alone 0.305 (floor 0.299)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.21→0.25): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.13 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 31% of attention's margin)
    # the answer's logit margin, 1.1: +0.8 from layer 1's attention, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 4.6, 1: 3, 2: 3.1, 3: -3.6, 4: -3.6, 5: -3.6, 6: 4.9, 7: -3.6, 8: -3.6, 9: 2.6}[j] + {0: -0.089, 1: 3.5, 2: -0.26, 3: -0.34, 4: -0.32, 5: -0.32, 6: -0.084, 7: -0.31, 8: -0.33, 9: 1}[j] * x[j] + {(0, 0): 0.45, (0, 1): 1.3, (0, 2): 0.31, (1, 0): 0.53, (1, 1): 4.5, (1, 2): 0.43, (2, 0): -0.13, (2, 1): -0.78, (2, 2): -0.24}[(min(above[j], 2), min(above[n - 1], 2))])
