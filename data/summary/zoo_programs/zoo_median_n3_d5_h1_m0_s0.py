def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.54 of max)
    # layer 0 passes on above: sufficiency 0.309 (position and value alone 0.086; with x_plus2 too, 0.565)
    # at the other tokens alone 0.725 (floor 0.689); at the readout token alone 0.399 (floor 0.176)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.41→0.62): OV 4 0.33→0.60, OV 0 0.35→0.61, OV 2 0.29→0.54, OV 3 0.48→0.62, OV 1 0.59→0.70
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.34 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
