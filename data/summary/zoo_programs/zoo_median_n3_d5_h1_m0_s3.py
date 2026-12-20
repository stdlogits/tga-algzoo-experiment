def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on above: sufficiency 0.649 (position and value alone 0.117; with avg too, 0.871)
    # at the other tokens alone 0.850 (floor 0.515); at the readout token alone 0.720 (floor 0.461)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.26→0.59): OV 1 0.08→0.46, OV 3 0.14→0.51, OV 4 0.26→0.61
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
