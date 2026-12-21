def second_argmax_n3(x):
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

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    m0 = [{(0, 0, 1): 3, (0, 0, 2): 2, (0, 1, 0): 4, (0, 1, 2): 5, (0, 2, 0): 3, (0, 2, 1): 4, (1, 0, 1): 8, (1, 0, 2): 8, (1, 1, 0): 8, (1, 1, 2): 8, (1, 2, 0): 8, (1, 2, 1): 8, (2, 0, 1): 1, (2, 0, 2): 6, (2, 1, 0): 0, (2, 1, 2): 1, (2, 2, 0): 7, (2, 2, 1): 6}.get((i, p00_rank0[i], p00_rank1[i]), 0) for i in range(n)]

    a10_m0 = [0.0] * n
    for i in range(n):
        vals = [m0[k] for k in range(n) if k >= 1 or (p00_rank0[i] >= 1 and p00_rank2[i] != 1)]
        a10_m0[i] = sum(vals) / len(vals) if vals else 0.0

    out = [1 if round(a10_m0[i], 6) == 4.5 else (2 if round(a10_m0[i], 6) == 4.666667 else (2 if round(a10_m0[i], 6) == 7 else (round(a10_m0[i], 6) == 6))) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.7562 (approximate)
#   layer 0 head 0: reads __pos[i], __pos[k], rank[k] (R2 0.9767) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(__pos, p00_rank0, p00_rank1) R2 0.6485
#   layer 0 MLP: reads i, p00_rank0[i], p00_rank1[i] (R2 0.9928) 
#   layer 1 head 0: reads m0[i], m0[k] (R2 0.9353) the top level holds 0.990 of the attention, one key in 0.00 of rows; values carry m0[k], rank[k]; output = f(a10_m0) R2 0.7559
#   layer 1 MLP: reads a10_m0[i] (R2 0.7215) 
#   readout: reads a10_m0[i] (R2 0.8130) 
