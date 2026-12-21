def median_n5(x):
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

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    g00_x_rank2 = [x[p00_rank2[i]] for i in range(n)]

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    g00_x_rank3 = [x[p00_rank3[i]] for i in range(n)]

    a10_a00_x = [0.0] * n
    for i in range(n):
        vals = [a00_x[k] for k in range(n) if k < 3]
        a10_a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [0.664062 * g00_x_rank2[i] + 0.023438 * a10_a00_x[i] + 0.179688 * g00_x_rank1[i] + 0.132812 * g00_x_rank3[i] + 0.0234 for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7670 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.7369) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.4353
#   layer 1 head 0: reads p00_rank0[i], p00_rank1[i], __pos[k], rank[k] (R2 0.8484) the top level holds 0.976 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank4[k], p00_rank3[k], x[k], a00_x[k], g00_x_rank0[k], g00_x_rank1[k], g00_x_rank2[k], g00_x_rank3[k]; output = f(a10_rank, p00_rank1, p00_rank3, p00_rank4) R2 0.1345
#   readout: reads g00_x_rank2[i], a10_a00_x[i], g00_x_rank1[i], g00_x_rank3[i] (R2 0.9457) 
