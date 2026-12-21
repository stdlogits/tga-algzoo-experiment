def second_argmax_n4(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    out = [p00_rank2[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n4: agreement with the model 0.9987 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5972) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0732
#   layer 0 MLP: reads rank[i], p00_rank2[i], p00_rank0[i], p00_rank1[i] (R2 0.7461) 
#   layer 1 head 0: reads m0[i], p00_rank1[i], m0[k], __pos[k] (R2 0.8531) the top level holds 0.991 of the attention, one key in 0.75 of rows; values carry m0[k], k; output = f(p00_rank2, m0, a10_m0, p00_rank3) R2 0.5915
#   layer 1 MLP: reads m0[i], p00_rank2[i], p00_rank3[i], p00_rank0[i] (R2 0.8216) 
#   readout: reads m1[i] (R2 0.9258) 
