def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.64 of max)
    # layer 0 passes on above: sufficiency 0.361 (position and value alone 0.119; with partner_mean too, 0.737)
    # at the other tokens alone 0.734 (floor 0.519); at the readout token alone 0.451 (floor 0.262)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.75): OV 6 0.43→0.76, OV 7 0.57→0.78, OV 5 0.61→0.79, OV 9 0.70→0.81
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.93 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
