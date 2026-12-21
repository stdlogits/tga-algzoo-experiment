def argmedian_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    out = [3 if p00_rank2[i] == 0 else (1 if p00_rank2[i] < 3 else p00_rank2[i]) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n5: agreement with the model 0.7963 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.5904) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.0617
#   layer 0 MLP: reads rank[i], i, p00_rank0[i], p00_rank3[i] (R2 0.8994) 
#   layer 1 head 0: reads m0[i], p00_rank4[i], p00_rank2[i], m0[k] (R2 0.8771) the top level holds 0.963 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank4[k], p00_rank0[k], p00_rank3[k]; output = f(p00_rank2, a10_m0, p00_rank4, p00_rank1) R2 0.6813
#   layer 1 MLP: reads p00_rank2[i], m0[i], p00_rank3[i], p00_rank4[i] (R2 0.4826) 
#   readout: reads p00_rank2[i] (R2 0.6762) 
