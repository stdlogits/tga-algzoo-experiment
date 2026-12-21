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

    out = [3 if p00_rank2[i] == 0 else (2 if p00_rank2[i] < 3 else p00_rank2[i]) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n5: agreement with the model 0.7887 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.5553) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0943
#   layer 0 MLP: reads rank[i], i, p00_rank0[i], p00_rank1[i] (R2 0.8577) 
#   layer 1 head 0: reads m0[i], p00_rank4[i], p00_rank3[i], m0[k] (R2 0.6815) the top level holds 0.963 of the attention, one key in 0.08 of rows; values carry m0[k], p00_rank4[k], p00_rank2[k], p00_rank0[k]; output = f(a10_m0, m0, p00_rank3, p00_rank4) R2 0.6743
#   layer 1 MLP: reads a10_m0[i], m0[i], p00_rank3[i], p00_rank4[i] (R2 0.4390) 
#   readout: reads p00_rank2[i] (R2 0.6594) 
