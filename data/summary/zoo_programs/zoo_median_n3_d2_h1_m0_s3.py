def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on above: sufficiency 0.166 (position and value alone 0.088; with top_other too, 0.480)
    # at the other tokens alone 0.495 (floor 0.371); at the readout token alone 0.270 (floor 0.050)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.30→0.52): OV 1 0.21→0.46, OV 0 0.43→0.61
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.28 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
