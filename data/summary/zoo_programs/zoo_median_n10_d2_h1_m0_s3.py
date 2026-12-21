def median_n10(x):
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

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    g00_x_rank3 = [x[p00_rank3[i]] for i in range(n)]

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    g00_x_rank4 = [x[p00_rank4[i]] for i in range(n)]

    p00_rank5 = [0] * n
    for i in range(n):
        p00_rank5[i] = max((k for k in range(n) if rank[k] == 5), key=lambda k: k, default=0)

    g00_x_rank5 = [x[p00_rank5[i]] for i in range(n)]

    a10_a00_x = [0.0] * n
    for i in range(n):
        vals = [a00_x[k] for k in range(n)]
        a10_a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [0.414062 * g00_x_rank5[i] + 0.320312 * g00_x_rank4[i] + 0.179688 * a10_a00_x[i] + 0.09375 * g00_x_rank3[i] + 0.0234 for i in range(n)]

    j = n - 1
    return out[j]

# median_n10: agreement with the model 0.7942 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5901) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.1240
#   layer 1 head 0: reads p00_rank2[i], __pos[k], rank[k], p00_rank6[k] (R2 0.7406) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank0[k], p00_rank9[k], a00_x[k], g00_x_rank3[k], g00_x_rank4[k], g00_x_rank5[k], g00_x_rank6[k], g00_x_rank7[k]; output = f(p00_rank9, p00_rank8, p00_rank6, p00_rank3) R2 0.5404
#   readout: reads g00_x_rank5[i], g00_x_rank4[i], a10_a00_x[i], g00_x_rank3[i] (R2 0.9576) 
