def second_argmax_n6(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if (i != 2 or (rank[i] >= 1 or k == i)) and rank[k] == 4), key=lambda k: k, default=0)

    out = [2 if p00_rank4[i] == 2 else (0 if p00_rank4[i] != 5 else 5) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n6: agreement with the model 0.7029 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.8416) the top level holds 0.992 of the attention, one key in 0.03 of rows; values carry k, rank[k], x[k]; output = f(c00_rank_lt_pos, rank, __pos) R2 0.4853
#   layer 1 head 0: reads p00_rank5[i], rank[i], __pos[k], rank[k] (R2 0.9400) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry c00_rank_lt_pos[k], rank[k], p00_rank5[k], p00_rank4[k]; output = f(a10_p00_rank5, a10_p00_rank4, p00_rank3, p00_rank2) R2 0.7496
#   readout: reads p00_rank4[i] (R2 0.3819) 
