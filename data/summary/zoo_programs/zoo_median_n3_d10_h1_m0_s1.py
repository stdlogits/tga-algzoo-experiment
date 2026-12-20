def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on above: sufficiency 0.538 (position and value alone 0.191; with avg too, 0.769)
    # at the other tokens alone 0.841 (floor 0.657); at the readout token alone 0.627 (floor 0.440)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.44→0.71): OV 5 0.43→0.78, OV 9 0.36→0.70, OV 1 0.20→0.52, OV 6 0.29→0.59, OV 8 0.59→0.78
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.96 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
