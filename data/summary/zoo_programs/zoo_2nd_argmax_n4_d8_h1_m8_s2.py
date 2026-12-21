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

# second_argmax_n4: agreement with the model 0.9994 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.6025) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0919
#   layer 0 MLP: reads rank[i], i, p00_rank2[i], p00_rank1[i] (R2 0.6765) 
#   layer 1 head 0: reads p00_rank3[i], p00_rank1[i], p00_rank0[i], m0[k] (R2 0.8168) the top level holds 0.989 of the attention, one key in 0.75 of rows; values carry m0[k], k, p00_rank3[k], p00_rank0[k]; output = f(p00_rank2, m0, a10_m0, p00_rank3) R2 0.6620
#   layer 1 MLP: reads a10_m0[i], p00_rank3[i], p00_rank2[i], p00_rank0[i] (R2 0.7149) 
#   readout: reads m1[i] (R2 0.9470) 
