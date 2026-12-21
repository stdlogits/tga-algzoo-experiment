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
            if (k + i == 3 or (k == i + 2 or k == i - 2)) and rank[k] < rank[i]:
                c00_rank_lt_rank[i] += 1

    a00_rank = [0.0] * n
    for i in range(n):
        vals = [rank[k] for k in range(n) if k + i == 3 or (k == i + 2 or k == i - 2)]
        a00_rank[i] = sum(vals) / len(vals) if vals else 0.0

    m0 = [{(0, 1, 0): 3, (0, 1, 1): 5, (0, 2, 0): 1, (0, 2, 1): 4, (0.5, 2, 2): 12, (1, 0, 0): 9, (1, 0, 1): 7, (1, 1, 2): 6, (1, 2, 0): 2, (1, 2, 1): 5, (1.5, 0, 2): 0, (2, 0, 0): 11, (2, 0, 1): 8, (2, 1, 0): 10, (2, 1, 1): 7}.get((round(a00_rank[i], 6), rank[i], i), 0) for i in range(n)]

    a10_m0 = [0.0] * n
    for i in range(n):
        vals = [m0[k] for k in range(n) if c00_rank_lt_rank[k] != round(a00_rank[k], 6)]
        a10_m0[i] = sum(vals) / len(vals) if vals else 0.0

    out = [2 if round(a10_m0[i], 6) == 7 else (2 if round(a10_m0[i], 6) == 9 else (round(a10_m0[i], 6) == 2)) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.8128 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.4915) the top level holds 0.982 of the attention, one key in 0.67 of rows; values carry rank[k], k, x[k]; output = f(a00_rank, rank, __pos) R2 0.3783
#   layer 0 MLP: reads a00_rank[i], rank[i], i (R2 0.6972) 
#   layer 1 head 0: reads rank[i], m0[k] (R2 0.7982) the top level holds 0.900 of the attention, one key in 0.33 of rows; values carry m0[k]; output = f(a10_m0) R2 0.6537
#   layer 1 MLP: reads a10_m0[i] (R2 0.8490) 
#   readout: reads a10_m0[i] (R2 0.8200) 
