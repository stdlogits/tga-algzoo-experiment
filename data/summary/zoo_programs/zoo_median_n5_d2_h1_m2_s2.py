def median_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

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

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    g00_x_rank4 = [x[p00_rank4[i]] for i in range(n)]

    out = [0.8125 * g00_x_rank2[i] + 0.117188 * g00_x_rank3[i] + 0.085938 * g00_x_rank1[i] - 0.03125 * g00_x_rank4[i] + 0.0234 for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7900 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.4624) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.7120
#   layer 0 MLP: reads rank[i], i, p00_rank0[i], p00_rank4[i] (R2 0.7530) 
#   layer 1 head 0: reads m0[i], p00_rank1[i], p00_rank0[i], m0[k] (R2 0.5765) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank1[k], p00_rank2[k], p00_rank4[k], x[k], a00_x[k], g00_x_rank1[k], g00_x_rank2[k], g00_x_rank3[k]; output = f(a10_m0, p00_rank1, p00_rank2, p00_rank4) R2 0.0729
#   layer 1 MLP: reads a10_m0[i], p00_rank4[i], p00_rank2[i], p00_rank1[i] (R2 0.0373) 
#   readout: reads g00_x_rank2[i], g00_x_rank3[i], g00_x_rank1[i], g00_x_rank4[i] (R2 0.9560) 
