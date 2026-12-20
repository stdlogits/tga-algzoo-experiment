def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.75 of max)
    # layer 0 passes on top_other: sufficiency 0.396 (position and value alone 0.263; with above too, 0.549)
    # at the other tokens alone 0.550 (floor 0.427); at the readout token alone 0.741 (floor 0.658)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.87→0.90): OV 2 0.55→0.82, OV 3 0.65→0.86, OV 4 0.63→0.78
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.07 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 6.5: +5.4 from layer 1's attention, +1.1 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 0.57, 1: 0.94, 2: 0.77, 3: 0.73, 4: 0.36, 5: 0.69, 6: 0.72, 7: 0.86}[j] * x[j] + -3.1 * (x[j] > top_other[j]) + 3.5 * x[j] * top_other[j])
