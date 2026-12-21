def median_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    p00_rank1 = [0] * n
    for i in range(n):
        p00_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    g00_x_rank1 = [x[p00_rank1[i]] for i in range(n)]

    out = [0.90625 * g00_x_rank1[i] + 0.09375 * a00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n3: agreement with the model 0.8473 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.5521) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.4989
#   layer 1 head 0: reads p00_rank2[i], __pos[k], rank[k] (R2 0.8033) the top level holds 0.990 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank2[k]; output = f(rank) R2 0.1834
#   readout: reads g00_x_rank1[i], a00_x[i] (R2 0.9767) 
