def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.71 of max)
    # layer 0 passes on above: sufficiency 0.337 (position and value alone 0.081; with x_plus2 too, 0.622)
    # at the other tokens alone 0.448 (floor 0.318); at the readout token alone 0.625 (floor 0.412)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.51→0.67): OV 1 0.34→0.54, OV 0 0.69→0.80
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.37 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
