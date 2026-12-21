def second_argmax_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank0 = [0] * n
    for i in range(n):
        p00_rank0[i] = max((k for k in range(n) if rank[k] == 0), key=lambda k: k, default=0)

    c10_p00_rank0_lt_pos = [0] * n
    for i in range(n):
        for k in range(n):
            if (rank[i] != 3 or rank[k] < 3) and p00_rank0[k] < i:
                c10_p00_rank0_lt_pos[i] += 1

    out = [3 if c10_p00_rank0_lt_pos[i] == 5 else (-c10_p00_rank0_lt_pos[i]) % 7 for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n5: agreement with the model 0.8330 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.6165) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.2310
#   layer 1 head 0: reads rank[i], p00_rank0[i], __pos[k], rank[k] (R2 0.8190) the top level holds 0.992 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank0[k], p00_rank1[k]; output = f(rank, p00_rank0, p00_rank1, p00_rank3) R2 0.7137
#   readout: reads c10_p00_rank0_lt_pos[i] (R2 0.7804) 
