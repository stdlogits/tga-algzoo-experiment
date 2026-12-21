def second_argmax_n4(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [3 if rank[i] == i - 1 else 2 for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n4: agreement with the model 0.9582 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.6176) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(p00_rank3, p00_rank2, p00_rank0, __pos) R2 0.3042
#   layer 0 MLP: reads i, rank[i], p00_rank3[i], p00_rank2[i] (R2 0.5754) 
#   layer 1 head 0: reads p00_rank1[i], p00_rank0[i], p00_rank2[i], m0[k] (R2 0.7163) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank1[k]; output = f(m0, a10_m0, p00_rank0) R2 0.5147
#   layer 1 MLP: reads m0[i], a10_m0[i] (R2 0.6193) 
#   readout: reads m0[i] (R2 0.9371) 
