def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    c00_rank_lt_rank = [0] * n
    for i in range(n):
        for k in range(n):
            if (k < 2 or i < 1) and rank[k] < rank[i]:
                c00_rank_lt_rank[i] += 1

    c10_c00_rank_lt_rank_eq_c00_rank_lt_rank = [0] * n
    for i in range(n):
        for k in range(n):
            if c00_rank_lt_rank[k] == c00_rank_lt_rank[i]:
                c10_c00_rank_lt_rank_eq_c00_rank_lt_rank[i] += 1

    out = [0 if c10_c00_rank_lt_rank_eq_c00_rank_lt_rank[i] + rank[i] == 1 else (1 if rank[i] != 1 else 2) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.8137 (approximate)
#   layer 0 head 0: reads __pos[i], __pos[k], rank[k] (R2 0.9977) the top level holds 0.998 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(__pos, c00_rank_lt_rank, a00_rank) R2 0.8307
#   layer 1 head 0: reads rank[i], c00_rank_lt_rank[k], __pos[k] (R2 0.7662) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, c00_rank_lt_rank[k], c00_rank_eq_pos[k]; output = f(c10_c00_rank_lt_rank1, rank) R2 0.7757
#   readout: reads rank[i], c10_c00_rank_lt_rank_eq_c00_rank_lt_rank[i] (R2 0.6049) 
