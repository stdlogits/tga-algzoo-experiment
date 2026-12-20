def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 1.00 of max)
    # layer 0 passes on above: sufficiency 0.382 (position and value alone 0.392; with avg too, 0.725)
    # at the other tokens alone 0.543 (floor 0.469); at the readout token alone 0.645 (floor 0.528)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.74): OV 1 0.28→0.62, OV 0 0.43→0.69
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.57 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
