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

    a10_a00_x = [0.0] * n
    for i in range(n):
        vals = [a00_x[k] for k in range(n) if rank[k] < 2 or k == 2]
        a10_a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [0.765625 * g00_x_rank1[i] + 0.25 * a10_a00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n3: agreement with the model 0.8091 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.6678) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.2974
#   layer 1 head 0: reads rank[i], rank[k], __pos[k] (R2 0.4617) the top level holds 0.906 of the attention, one key in 0.00 of rows; values carry k, p00_rank0[k], p00_rank1[k], x[k], a00_x[k], g00_x_rank0[k], g00_x_rank1[k], g00_x_rank2[k]; output = f(rank, p00_rank0) R2 0.0321
#   readout: reads g00_x_rank1[i], a10_a00_x[i] (R2 0.9636) 
