def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank0 = [0] * n
    for i in range(n):
        p00_rank0[i] = max((k for k in range(n) if rank[k] == 0), key=lambda k: k, default=0)

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    m0 = [{(0, 0, 0): 6, (0, 1, 1): 6, (0, 2, 2): 5, (1, 0, 1): 11, (1, 0, 2): 9, (1, 1, 0): 10, (1, 1, 2): 8, (1, 2, 0): 7, (1, 2, 1): 7, (2, 0, 1): 1, (2, 0, 2): 0, (2, 1, 0): 3, (2, 1, 2): 2, (2, 2, 0): 4, (2, 2, 1): 4}.get((rank[i], i, p00_rank0[i]), 0) for i in range(n)]

    p10 = [0] * n
    for i in range(n):
        p10[i] = max((k for k in range(n) if k + p00_rank2[i] == 1 or (rank[k] == p00_rank2[i] - 1 and k < 2)), key=lambda k: k, default=0)

    g10_m0 = [m0[p10[i]] for i in range(n)]

    out = [0 if g10_m0[i] == 9 else (0 if g10_m0[i] == 11 else (1 if g10_m0[i] != 6 else 2)) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9994 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.4942) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0686
#   layer 0 MLP: reads rank[i], i, p00_rank0[i] (R2 0.7856) 
#   layer 1 head 0: reads p00_rank2[i], m0[k] (R2 0.8297) the top level holds 0.870 of the attention, one key in 1.00 of rows; values carry m0[k], p00_rank0[k]; output = f(g10_m0, p00_rank0) R2 0.6676
#   layer 1 MLP: reads g10_m0[i], p00_rank0[i] (R2 0.8539) (re-encodes its inputs)
#   readout: reads g10_m0[i] (R2 0.9731) 
