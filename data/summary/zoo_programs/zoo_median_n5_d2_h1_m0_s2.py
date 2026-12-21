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

    out = [0.71875 * g10_x_rank2[i] + 0.1875 * g10_x_rank3[i] + 0.1875 * g10_x_rank1[i] - 0.125 * a10_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7598 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.9297) the top level holds 0.958 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(w00, rank, a00_rank, __pos) R2 0.9695
#   layer 1 head 0: reads a00_rank[i], c00_pos_lt_rank[k], __pos[k], rank[k] (R2 0.5979) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry w00[k], rank[k], a00_rank[k], k, x[k], a00_x[k]; output = f(a00_rank, rank) R2 0.1342
#   readout: reads g10_x_rank2[i], g10_x_rank3[i], g10_x_rank1[i], a10_x[i] (R2 0.9424) 
