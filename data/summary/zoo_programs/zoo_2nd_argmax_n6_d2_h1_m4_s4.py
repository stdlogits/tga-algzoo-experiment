def second_argmax_n6(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    out = [3 if p00_rank4[i] < 2 else (4 if p00_rank4[i] == 2 else p00_rank4[i]) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n6: agreement with the model 0.8102 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.6223) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.3124
#   layer 0 MLP: reads i, rank[i], p00_rank0[i], p00_rank1[i] (R2 0.9166) 
#   layer 1 head 0: reads m0[i], p00_rank5[i], p00_rank2[i], m0[k] (R2 0.7788) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank0[k], p00_rank2[k], p00_rank3[k]; output = f(a10_m0, p00_rank5, p00_rank2, p00_rank3) R2 0.7919
#   layer 1 MLP: reads m0[i], a10_m0[i], p00_rank4[i], p00_rank5[i] (R2 0.8596) 
#   readout: reads p00_rank4[i] (R2 0.6326) 
