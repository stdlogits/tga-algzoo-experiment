def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on above: sufficiency 0.333 (position and value alone 0.349; with avg too, 0.727)
    # at the other tokens alone 0.506 (floor 0.447); at the readout token alone 0.619 (floor 0.479)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.48→0.72): OV 0 0.38→0.67, OV 1 0.50→0.74, MLP 1 0.54→0.70, MLP 0 0.62→0.76
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.58 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
