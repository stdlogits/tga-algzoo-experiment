def second_argmax_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    out = [1 if p00_rank3[i] == 1 else (4 if p00_rank3[i] == 4 else (p00_rank3[i] == 2)) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n5: agreement with the model 0.9090 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.5724) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.3108
#   layer 0 MLP: reads rank[i], i, p00_rank0[i], p00_rank1[i] (R2 0.8926) 
#   layer 1 head 0: reads m0[i], p00_rank2[i], p00_rank0[i], m0[k] (R2 0.6998) the top level holds 0.991 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank0[k], p00_rank2[k], p00_rank1[k]; output = f(m0, p00_rank3, a10_m0, c10_p00_rank0_lt_p00_rank2) R2 0.6001
#   layer 1 MLP: reads m0[i], p00_rank3[i], a10_m0[i], p00_rank0[i] (R2 0.5689) 
#   readout: reads p00_rank3[i] (R2 0.7107) 
