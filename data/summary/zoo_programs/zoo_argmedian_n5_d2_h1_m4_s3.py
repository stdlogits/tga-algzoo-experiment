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

    out = [4 if p00_rank2[i] == 4 else (p00_rank2[i] == 1) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n5: agreement with the model 0.8633 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.5824) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0071
#   layer 0 MLP: reads i, rank[i], p00_rank3[i], p00_rank4[i] (R2 0.8754) 
#   layer 1 head 0: reads m0[i], p00_rank1[i], p00_rank4[i], m0[k] (R2 0.8530) the top level holds 0.961 of the attention, one key in 0.03 of rows; values carry m0[k], k, p00_rank0[k], p00_rank4[k]; output = f(p00_rank2, a10_m0, c10_p00_rank4_lt_p00_rank1, p00_rank4) R2 0.5922
#   layer 1 MLP: reads p00_rank2[i], a10_m0[i], c10_p00_rank4_lt_p00_rank1[i], p00_rank0[i] (R2 0.5536) 
#   readout: reads p00_rank2[i] (R2 0.7005) 
