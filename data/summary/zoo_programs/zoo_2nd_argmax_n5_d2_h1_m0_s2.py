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

    p00_rank1 = [0] * n
    for i in range(n):
        p00_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    out = [{(0, 0, 4, 1): 0, (0, 0, 4, 2): 0, (0, 0, 4, 3): 0, (0, 1, 1, 4): 0, (0, 1, 2, 4): 0, (0, 1, 3, 4): 0, (0, 2, 1, 2): 0, (0, 2, 1, 3): 0, (0, 2, 2, 1): 0, (0, 2, 2, 3): 0, (0, 2, 3, 1): 0, (0, 2, 3, 2): 0, (0, 4, 1, 2): 1, (0, 4, 1, 3): 1, (0, 4, 2, 1): 4, (0, 4, 2, 3): 1, (0, 4, 3, 1): 4, (0, 4, 3, 2): 1, (1, 0, 4, 0): 0, (1, 0, 4, 2): 0, (1, 0, 4, 3): 0, (1, 1, 0, 4): 0, (1, 1, 2, 4): 0, (1, 1, 3, 4): 0, (1, 2, 0, 2): 0, (1, 2, 0, 3): 0, (1, 2, 2, 0): 0, (1, 2, 2, 3): 0, (1, 2, 3, 0): 0, (1, 2, 3, 2): 0, (1, 4, 0, 2): 1, (1, 4, 0, 3): 1, (1, 4, 2, 0): 4, (1, 4, 2, 3): 1, (1, 4, 3, 0): 1, (1, 4, 3, 2): 1, (2, 0, 4, 0): 2, (2, 0, 4, 1): 2, (2, 0, 4, 3): 2, (2, 1, 0, 4): 2, (2, 1, 1, 4): 2, (2, 1, 3, 4): 2, (2, 2, 0, 1): 3, (2, 2, 0, 3): 3, (2, 2, 1, 0): 3, (2, 2, 1, 3): 3, (2, 2, 3, 0): 2, (2, 2, 3, 1): 3, (2, 4, 0, 1): 3, (2, 4, 0, 3): 4, (2, 4, 1, 0): 3, (2, 4, 1, 3): 4, (2, 4, 3, 0): 4, (2, 4, 3, 1): 4, (3, 0, 4, 0): 2, (3, 0, 4, 1): 2, (3, 0, 4, 2): 2, (3, 1, 0, 4): 2, (3, 1, 1, 4): 2, (3, 1, 2, 4): 2, (3, 2, 0, 1): 3, (3, 2, 0, 2): 2, (3, 2, 1, 0): 3, (3, 2, 1, 2): 2, (3, 2, 2, 0): 3, (3, 2, 2, 1): 2, (3, 4, 0, 1): 3, (3, 4, 0, 2): 4, (3, 4, 1, 0): 3, (3, 4, 1, 2): 4, (3, 4, 2, 0): 4, (3, 4, 2, 1): 4, (4, 3, 0, 1): 4, (4, 3, 0, 2): 4, (4, 3, 0, 3): 4, (4, 3, 1, 0): 4, (4, 3, 1, 2): 4, (4, 3, 1, 3): 4, (4, 3, 2, 0): 4, (4, 3, 2, 1): 4, (4, 3, 2, 3): 4, (4, 3, 3, 0): 4, (4, 3, 3, 1): 4, (4, 3, 3, 2): 4}.get((p00_rank3[i], rank[i], p00_rank0[i], p00_rank1[i]), 0) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n5: agreement with the model 0.7082 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5381) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.3362
#   layer 1 head 0: reads rank[i], p00_rank0[i], __pos[k], rank[k] (R2 0.6327) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank0[k], p00_rank1[k]; output = f(rank, p00_rank3, p00_rank2, p00_rank4) R2 0.6550
#   readout: reads p00_rank3[i], rank[i], p00_rank0[i], p00_rank1[i] (R2 0.6535) 
