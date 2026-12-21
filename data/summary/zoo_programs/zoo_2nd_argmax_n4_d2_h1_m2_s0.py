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

    out = [2 if p00_rank2[i] == 0 else p00_rank2[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n4: agreement with the model 0.9297 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.4395) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.0290
#   layer 0 MLP: reads i, rank[i], p00_rank3[i], p00_rank2[i] (R2 0.8798) 
#   layer 1 head 0: reads m0[i], p00_rank1[i], p00_rank0[i], m0[k] (R2 0.7423) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank1[k]; output = f(m0, p00_rank1) R2 0.5806
#   layer 1 MLP: reads m0[i], p00_rank1[i], p00_rank0[i] (R2 0.8279) 
#   readout: reads p00_rank2[i] (R2 0.7027) 
