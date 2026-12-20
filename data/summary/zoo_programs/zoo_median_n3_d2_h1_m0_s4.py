def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.78 of max)
    # layer 0 passes on above: sufficiency 0.283 (position and value alone 0.325; with avg too, 0.623)
    # at the other tokens alone 0.420 (floor 0.398); at the readout token alone 0.683 (floor 0.558)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.54→0.75): OV 0 0.46→0.73, OV 1 0.62→0.78
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.55 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
