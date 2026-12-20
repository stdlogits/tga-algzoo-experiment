def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.80 of max)
    # layer 0 passes on above: sufficiency -0.036 (position and value alone -0.138; with partner_mean too, 0.474)
    # at the other tokens alone 0.199 (floor -0.021); at the readout token alone 0.375 (floor 0.197)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.43→0.66): OV 1 0.04→0.32, OV 0 0.45→0.68, MLP 0 0.59→0.74
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.19 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
