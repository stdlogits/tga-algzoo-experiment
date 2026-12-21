def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    c00_pos_eq_rank = [0] * n
    for i in range(n):
        for k in range(n):
            if ({(0, 0, 0, 0): 1, (0, 0, 1, 1): 0, (0, 0, 1, 2): 0, (0, 0, 2, 1): 0, (0, 0, 2, 2): 0, (0, 1, 0, 1): 1, (0, 1, 0, 2): 1, (0, 1, 1, 0): 1, (0, 1, 2, 1): 0, (0, 1, 2, 2): 0, (0, 2, 0, 1): 1, (0, 2, 0, 2): 1, (0, 2, 1, 1): 1, (0, 2, 1, 2): 1, (0, 2, 2, 0): 1, (1, 0, 0, 1): 1, (1, 0, 1, 0): 1, (1, 0, 1, 2): 1, (1, 0, 2, 0): 1, (1, 0, 2, 2): 1, (1, 1, 0, 0): 0, (1, 1, 0, 2): 1, (1, 1, 1, 1): 1, (1, 1, 2, 0): 1, (1, 1, 2, 2): 1, (1, 2, 0, 0): 0, (1, 2, 0, 2): 0, (1, 2, 1, 0): 0, (1, 2, 1, 2): 0, (1, 2, 2, 1): 1, (2, 0, 0, 2): 1, (2, 0, 1, 0): 1, (2, 0, 1, 1): 1, (2, 0, 2, 0): 1, (2, 0, 2, 1): 1, (2, 1, 0, 0): 1, (2, 1, 0, 1): 1, (2, 1, 1, 2): 0, (2, 1, 2, 0): 0, (2, 1, 2, 1): 0, (2, 2, 0, 0): 1, (2, 2, 0, 1): 1, (2, 2, 1, 0): 1, (2, 2, 1, 1): 1, (2, 2, 2, 2): 0}.get((i, rank[i], rank[k], k), 0) == 1) and k == rank[i]:
                c00_pos_eq_rank[i] += 1

    a00_pos = [0.0] * n
    for i in range(n):
        vals = [k for k in range(n) if {(0, 0, 0, 0): 1, (0, 0, 1, 1): 0, (0, 0, 1, 2): 0, (0, 0, 2, 1): 0, (0, 0, 2, 2): 0, (0, 1, 0, 1): 1, (0, 1, 0, 2): 1, (0, 1, 1, 0): 1, (0, 1, 2, 1): 0, (0, 1, 2, 2): 0, (0, 2, 0, 1): 1, (0, 2, 0, 2): 1, (0, 2, 1, 1): 1, (0, 2, 1, 2): 1, (0, 2, 2, 0): 1, (1, 0, 0, 1): 1, (1, 0, 1, 0): 1, (1, 0, 1, 2): 1, (1, 0, 2, 0): 1, (1, 0, 2, 2): 1, (1, 1, 0, 0): 0, (1, 1, 0, 2): 1, (1, 1, 1, 1): 1, (1, 1, 2, 0): 1, (1, 1, 2, 2): 1, (1, 2, 0, 0): 0, (1, 2, 0, 2): 0, (1, 2, 1, 0): 0, (1, 2, 1, 2): 0, (1, 2, 2, 1): 1, (2, 0, 0, 2): 1, (2, 0, 1, 0): 1, (2, 0, 1, 1): 1, (2, 0, 2, 0): 1, (2, 0, 2, 1): 1, (2, 1, 0, 0): 1, (2, 1, 0, 1): 1, (2, 1, 1, 2): 0, (2, 1, 2, 0): 0, (2, 1, 2, 1): 0, (2, 2, 0, 0): 1, (2, 2, 0, 1): 1, (2, 2, 1, 0): 1, (2, 2, 1, 1): 1, (2, 2, 2, 2): 0}.get((i, rank[i], rank[k], k), 0) == 1]
        a00_pos[i] = sum(vals) / len(vals) if vals else 0.0

    c10_a00_pos_eq_c00_pos_eq_rank = [0] * n
    for i in range(n):
        for k in range(n):
            if a00_pos[k] == c00_pos_eq_rank[i]:
                c10_a00_pos_eq_c00_pos_eq_rank[i] += 1

    out = [2 if rank[i] == 1 else (c10_a00_pos_eq_c00_pos_eq_rank[i] > 0) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.7936 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.7924) the top level holds 0.962 of the attention, one key in 0.33 of rows; values carry k, rank[k], x[k]; output = f(a00_rank, c00_pos_lt_rank, __pos, c00_pos_eq_rank) R2 0.6540
#   layer 1 head 0: reads c00_pos_eq_rank[i], a00_rank[k], __pos[k] (R2 0.8789) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], a00_pos[k]; output = f(c10_a00_pos_eq_c00_pos_eq_rank, rank) R2 0.6954
#   readout: reads c10_a00_pos_eq_c00_pos_eq_rank[i], rank[i] (R2 0.4865) 
