def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.97 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.658 (position and value alone 0.641; with avg too, 0.836)
    # at the other tokens alone 0.837 (floor 0.660); at the readout token alone 0.692 (floor 0.629)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.85→0.95): MLP 5 0.28→0.81, MLP 1 0.65→0.92, OV 1 0.61→0.84, MLP 4 0.76→0.94, OV 0 0.67→0.84
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0, 3: 0.04, 4: 0.47, 5: 0.46, 6: 0.048, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
