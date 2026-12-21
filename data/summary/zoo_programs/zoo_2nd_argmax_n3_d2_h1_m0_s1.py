def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank1 = [0] * n
    for i in range(n):
        p00_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    out = [p00_rank1[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9646 (approximate)
#   layer 0 head 0: reads __pos[i], __pos[k], rank[k] (R2 0.9584) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.9356
#   layer 1 head 0: reads p00_rank0[i], p00_rank1[i], __pos[k] (R2 0.5394) the top level holds 0.959 of the attention, one key in 0.17 of rows; values carry rank[k], k, p00_rank0[k], p00_rank1[k], x[k]; output = f(c10_p00_rank0_eq_pos, p00_rank1, p00_rank0) R2 0.5212
#   readout: reads p00_rank1[i] (R2 0.7324) 
