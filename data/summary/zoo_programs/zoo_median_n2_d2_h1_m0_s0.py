def median_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.67 of max)
    # layer 0 passes on avg: sufficiency 0.981 (position and value alone 0.969)
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.71→0.95): OV 1 0.69→0.99
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * avg[j] for j in range(n))
