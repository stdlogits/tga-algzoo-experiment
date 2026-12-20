def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.74 of max)
    # layer 0 passes on above: sufficiency 0.446 (position and value alone 0.224; with avg too, 0.641)
    # at the other tokens alone 0.575 (floor 0.377); at the readout token alone 0.647 (floor 0.624)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.79→0.88): OV 0 0.45→0.66, MLP 1 0.71→0.82, MLP 0 0.76→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.36 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
