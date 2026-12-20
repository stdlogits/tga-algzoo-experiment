def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on above: sufficiency 0.363 (position and value alone 0.212; with avg too, 0.622)
    # at the other tokens alone 0.701 (floor 0.696); at the readout token alone 0.315 (floor 0.146)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.32→0.64): OV 0 0.33→0.66, OV 1 0.20→0.43
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.28 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
