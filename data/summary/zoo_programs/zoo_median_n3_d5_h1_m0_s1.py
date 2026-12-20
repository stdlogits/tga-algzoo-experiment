def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.73 of max)
    # layer 0 passes on above: sufficiency 0.576 (position and value alone 0.516; with x_plus1 too, 0.828)
    # at the other tokens alone 0.640 (floor 0.617); at the readout token alone 0.757 (floor 0.655)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.47→0.68): OV 0 0.23→0.56, OV 3 0.28→0.58, OV 1 0.53→0.76, OV 4 0.28→0.43
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.51 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
