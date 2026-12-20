def median_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.32 of max)
    # layer 0 passes on above: sufficiency 0.429 (position and value alone 0.281; with x_plus1 too, 0.630)
    # at the other tokens alone 0.746 (floor 0.704); at the readout token alone 0.501 (floor 0.360)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.51→0.67): OV 3 0.18→0.47, OV 4 0.28→0.57, OV 0 0.46→0.61
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.43 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
