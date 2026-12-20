def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.89 of max)
    # layer 0 passes on x_plus1: sufficiency 0.378 (position and value alone 0.272; with avg too, 0.423)
    # at the other tokens alone 0.755 (floor 0.611); at the readout token alone 0.445 (floor 0.424)
    # units that carry it (R² from position and value → with x_plus1; all of layer 0's units 0.72→0.74): no single unit
    x_plus1 = [x[(i + 1) % n] for i in range(n)]

    # layer 1 · readout attention: 0.08 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 18% of attention's margin)
    # the answer's logit margin, 0.3: +0.4 from layer 1's attention, -0.1 from the readout token's own residual
    return max(range(n), key=lambda j: 0.064 * x[j] + -0.27 * x[j] ** 2 + 0.03 * (x[j] > x[n - 1]) + {0: -2.5, 1: -2.5, 2: -2.5, 3: 6.3, 4: -2.5, 5: -2.5, 6: -2.5, 7: -2.5, 8: -2.5, 9: 6.9, 10: 6.5}[j] + {0: 0.14, 1: 0.16, 2: 0.15, 3: -0.1, 4: 0.15, 5: 0.15, 6: 0.16, 7: 0.16, 8: 0.15, 9: 0.021, 10: -0.45}[j] * x[j] + 0.051 * (x[j] > x_plus1[j]) + 0.042 * (x_plus1[j] > x[n - 1]))
