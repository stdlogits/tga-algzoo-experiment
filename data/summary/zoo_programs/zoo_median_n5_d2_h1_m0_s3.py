def median_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    a10_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a10_x[i] = sum(vals) / len(vals) if vals else 0.0

    p10_rank1 = [0] * n
    for i in range(n):
        p10_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    g10_x_rank1 = [x[p10_rank1[i]] for i in range(n)]

    p10_rank2 = [0] * n
    for i in range(n):
        p10_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    g10_x_rank2 = [x[p10_rank2[i]] for i in range(n)]

    p10_rank3 = [0] * n
    for i in range(n):
        p10_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    g10_x_rank3 = [x[p10_rank3[i]] for i in range(n)]

    out = [0.515625 * g10_x_rank2[i] - 0.015625 * a10_x[i] + 0.265625 * g10_x_rank1[i] + 0.234375 * g10_x_rank3[i] + 0.0156 for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7711 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.8285) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(__pos, rank) R2 0.6047
#   layer 1 head 0: reads rank[i], rank[k], __pos[k] (R2 0.8453) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(p10_rank0, p10_rank1, p10_rank2, p10_rank3) R2 0.3367
#   readout: reads g10_x_rank2[i], a10_x[i], g10_x_rank1[i], g10_x_rank3[i] (R2 0.9477) 
