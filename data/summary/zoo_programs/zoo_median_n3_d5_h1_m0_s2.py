def median_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.23 of max)
    # layer 0 passes on above: sufficiency 0.359 (position and value alone 0.159; with partner_mean too, 0.681)
    # at the other tokens alone 0.728 (floor 0.693); at the readout token alone 0.478 (floor 0.287)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.51→0.62): OV 0 0.43→0.60, OV 3 0.42→0.55, OV 1 0.42→0.53
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.44 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
