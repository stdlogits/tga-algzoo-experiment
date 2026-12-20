def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on above: sufficiency 0.469 (position and value alone 0.202; with avg too, 0.785)
    # at the other tokens alone 0.799 (floor 0.657); at the readout token alone 0.538 (floor 0.327)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.42→0.71): OV 6 0.38→0.73, OV 2 0.42→0.73, OV 9 0.45→0.76, OV 4 0.34→0.60, OV 3 0.41→0.66
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
