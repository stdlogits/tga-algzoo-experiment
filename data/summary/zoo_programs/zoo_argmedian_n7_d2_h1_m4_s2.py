def argmedian_n7(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    out = [0 if p00_rank3[i] == 0 else (0 if p00_rank3[i] == 4 else (2 if p00_rank3[i] != 6 else 6)) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n7: agreement with the model 0.8193 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5361) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0292
#   layer 0 MLP: reads rank[i], i, p00_rank2[i], p00_rank0[i] (R2 0.9183) 
#   layer 1 head 0: reads m0[i], p00_rank5[i], p00_rank1[i], m0[k] (R2 0.6594) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank1[k], p00_rank6[k], p00_rank5[k]; output = f(p00_rank3, m0, a10_m0, p00_rank1) R2 0.7207
#   layer 1 MLP: reads m0[i], a10_m0[i], p00_rank3[i], p00_rank6[i] (R2 0.9166) 
#   readout: reads p00_rank3[i] (R2 0.5147) 
