def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on above: sufficiency 0.743 (position and value alone 0.473; with x_plus2 too, 0.757)
    # at the other tokens alone 0.826 (floor 0.752); at the readout token alone 0.753 (floor 0.597)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.48→0.78): OV 1 0.33→0.76, OV 0 0.64→0.81
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.45 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
