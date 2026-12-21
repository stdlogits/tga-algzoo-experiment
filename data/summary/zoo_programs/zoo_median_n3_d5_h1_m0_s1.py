def median_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if {(0, 0, 0, 0): 1, (0, 0, 1, 1): 1, (0, 0, 1, 2): 1, (0, 0, 2, 1): 1, (0, 0, 2, 2): 1, (0, 1, 0, 1): 0, (0, 1, 0, 2): 0, (0, 1, 1, 0): 1, (0, 1, 2, 1): 1, (0, 1, 2, 2): 1, (0, 2, 0, 1): 1, (0, 2, 0, 2): 1, (0, 2, 1, 1): 1, (0, 2, 1, 2): 1, (0, 2, 2, 0): 1, (1, 0, 0, 1): 1, (1, 0, 1, 0): 1, (1, 0, 1, 2): 1, (1, 0, 2, 0): 1, (1, 0, 2, 2): 1, (1, 1, 0, 0): 1, (1, 1, 0, 2): 1, (1, 1, 1, 1): 1, (1, 1, 2, 0): 1, (1, 1, 2, 2): 1, (1, 2, 0, 0): 1, (1, 2, 0, 2): 1, (1, 2, 1, 0): 1, (1, 2, 1, 2): 1, (1, 2, 2, 1): 1, (2, 0, 0, 2): 0, (2, 0, 1, 0): 1, (2, 0, 1, 1): 1, (2, 0, 2, 0): 0, (2, 0, 2, 1): 0, (2, 1, 0, 0): 1, (2, 1, 0, 1): 1, (2, 1, 1, 2): 1, (2, 1, 2, 0): 1, (2, 1, 2, 1): 1, (2, 2, 0, 0): 1, (2, 2, 0, 1): 1, (2, 2, 1, 0): 1, (2, 2, 1, 1): 1, (2, 2, 2, 2): 1}.get((rank[i], i, k, rank[k]), 0) == 1]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    p00_rank0 = [0] * n
    for i in range(n):
        p00_rank0[i] = max((k for k in range(n) if ({(0, 0, 0, 0): 1, (0, 0, 1, 1): 1, (0, 0, 1, 2): 1, (0, 0, 2, 1): 1, (0, 0, 2, 2): 1, (0, 1, 0, 1): 0, (0, 1, 0, 2): 0, (0, 1, 1, 0): 1, (0, 1, 2, 1): 1, (0, 1, 2, 2): 1, (0, 2, 0, 1): 1, (0, 2, 0, 2): 1, (0, 2, 1, 1): 1, (0, 2, 1, 2): 1, (0, 2, 2, 0): 1, (1, 0, 0, 1): 1, (1, 0, 1, 0): 1, (1, 0, 1, 2): 1, (1, 0, 2, 0): 1, (1, 0, 2, 2): 1, (1, 1, 0, 0): 1, (1, 1, 0, 2): 1, (1, 1, 1, 1): 1, (1, 1, 2, 0): 1, (1, 1, 2, 2): 1, (1, 2, 0, 0): 1, (1, 2, 0, 2): 1, (1, 2, 1, 0): 1, (1, 2, 1, 2): 1, (1, 2, 2, 1): 1, (2, 0, 0, 2): 0, (2, 0, 1, 0): 1, (2, 0, 1, 1): 1, (2, 0, 2, 0): 0, (2, 0, 2, 1): 0, (2, 1, 0, 0): 1, (2, 1, 0, 1): 1, (2, 1, 1, 2): 1, (2, 1, 2, 0): 1, (2, 1, 2, 1): 1, (2, 2, 0, 0): 1, (2, 2, 0, 1): 1, (2, 2, 1, 0): 1, (2, 2, 1, 1): 1, (2, 2, 2, 2): 1}.get((rank[i], i, k, rank[k]), 0) == 1) and rank[k] == 0), key=lambda k: k, default=0)

    g00_x_rank0 = [x[p00_rank0[i]] for i in range(n)]

    a10_a00_x = [0.0] * n
    for i in range(n):
        vals = [a00_x[k] for k in range(n) if k < 2]
        a10_a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    a10_g00_x_rank0 = [0.0] * n
    for i in range(n):
        vals = [g00_x_rank0[k] for k in range(n) if k < 2]
        a10_g00_x_rank0[i] = sum(vals) / len(vals) if vals else 0.0

    out = [1.160156 * a00_x[i] - 0.199219 * g00_x_rank0[i] + 0.128906 * a10_a00_x[i] - 0.089844 * a10_g00_x_rank0[i] - 0.2148 for i in range(n)]

    j = n - 1
    return out[j]

# median_n3: agreement with the model 0.5348 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.8836) the top level holds 0.983 of the attention, one key in 0.11 of rows; values carry k, rank[k], x[k]; output = f(w00, rank, __pos, c00_rank_eq_pos) R2 0.5202
#   layer 1 head 0: reads rank[i], __pos[k], rank[k] (R2 0.8393) the top level holds 0.992 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank0[k], c00_rank_eq_pos[k], x[k], a00_x[k], g00_x_rank0[k]; output = f(c10_p00_rank0_eq_pos, c10_c00_rank_eq_pos_eq_c00_rank_eq_pos, rank, p00_rank0) R2 0.4222
#   readout: reads a00_x[i], g00_x_rank0[i], a10_a00_x[i], a10_g00_x_rank0[i] (R2 0.7836) 
