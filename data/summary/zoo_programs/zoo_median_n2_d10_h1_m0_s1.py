def median_n2(x):
    n = len(x)

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k <= i]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [a00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9980 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k] (R2 0.6866) the top level holds 0.990 of the attention, one key in 0.50 of rows; values carry k, rank[k], x[k]; output = f(c00_rank1, __pos, rank) R2 0.1633
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.3816) the top level holds 0.999 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k], a00_x[k]; output = f(rank) R2 0.2882
#   readout: reads a00_x[i] (R2 1.0000) 
