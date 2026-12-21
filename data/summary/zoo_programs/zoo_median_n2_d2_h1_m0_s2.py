def median_n2(x):
    n = len(x)

    a10_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a10_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [a10_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9809 (approximate)
#   layer 0 head 0: reads __pos[i], rank[k], __pos[k] (R2 0.3223) the top level holds 0.913 of the attention, one key in 0.50 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0131
#   layer 1 head 0: reads rank[i], c00_pos0[k], __pos[k] (R2 0.1770) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k], a00_x[k], g00_x_rank1[k]; output = f(rank) R2 0.0296
#   readout: reads a10_x[i] (R2 0.9996) 
