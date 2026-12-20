def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.80 of max)
    # layer 0 passes on above: sufficiency 0.511 (position and value alone 0.462; with x_plus4 too, 0.786)
    # at the other tokens alone 0.803 (floor 0.790); at the readout token alone 0.553 (floor 0.499)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.63→0.72): OV 0 0.55→0.67
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.26 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
