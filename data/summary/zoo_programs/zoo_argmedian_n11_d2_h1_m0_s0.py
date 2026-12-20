def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.749 (position and value alone 0.573; with avg too, 0.779)
    # at the other tokens alone 0.851 (floor 0.751); at the readout token alone 0.856 (floor 0.728)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.84→0.92): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.13 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 24% of attention's margin)
    return max(range(n), key=lambda j: 0.51 * (x[j] > x[n - 1]) + {0: -3.5, 1: -3.5, 2: -3.5, 3: -3.5, 4: -3.5, 5: 5, 6: -3.5, 7: 4.4, 8: 5.6, 9: 1, 10: 4.9}[j] + {0: -0.6, 1: -0.51, 2: -0.4, 3: -0.18, 4: 0.48, 5: 1.1, 6: 0.028}[min(above[j], 6)])
