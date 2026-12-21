def median_n2(x):
    n = len(x)

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k < 1 or k > i]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    p10 = [0] * n
    for i in range(n):
        p10[i] = max((k for k in range(n) if k < 1), key=lambda k: k, default=0)

    g10_a00_x = [a00_x[p10[i]] for i in range(n)]

    out = [g10_a00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9970 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k] (R2 0.8693) the top level holds 0.993 of the attention, one key in 0.50 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.4968
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.7075) the top level holds 1.000 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k], a00_x[k]; output = f(rank) R2 0.0293
#   readout: reads g10_a00_x[i] (R2 1.0000) 
