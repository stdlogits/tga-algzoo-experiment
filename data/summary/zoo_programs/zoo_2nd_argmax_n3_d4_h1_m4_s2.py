def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00 = [0] * n
    for i in range(n):
        p00[i] = max((k for k in range(n) if {(0, 0, 0, 0): 0, (0, 0, 1, 1): 0, (0, 0, 1, 2): 0, (0, 0, 2, 1): 1, (0, 0, 2, 2): 1, (0, 1, 0, 1): 0, (0, 1, 0, 2): 0, (0, 1, 1, 0): 0, (0, 1, 2, 1): 1, (0, 1, 2, 2): 1, (0, 2, 0, 1): 0, (0, 2, 0, 2): 0, (0, 2, 1, 1): 0, (0, 2, 1, 2): 0, (0, 2, 2, 0): 1, (1, 0, 0, 1): 1, (1, 0, 1, 0): 0, (1, 0, 1, 2): 0, (1, 0, 2, 0): 0, (1, 0, 2, 2): 0, (1, 1, 0, 0): 1, (1, 1, 0, 2): 1, (1, 1, 1, 1): 0, (1, 1, 2, 0): 0, (1, 1, 2, 2): 0, (1, 2, 0, 0): 1, (1, 2, 0, 2): 1, (1, 2, 1, 0): 0, (1, 2, 1, 2): 0, (1, 2, 2, 1): 0, (2, 0, 0, 2): 0, (2, 0, 1, 0): 0, (2, 0, 1, 1): 0, (2, 0, 2, 0): 1, (2, 0, 2, 1): 1, (2, 1, 0, 0): 0, (2, 1, 0, 1): 0, (2, 1, 1, 2): 0, (2, 1, 2, 0): 1, (2, 1, 2, 1): 1, (2, 2, 0, 0): 0, (2, 2, 0, 1): 0, (2, 2, 1, 0): 0, (2, 2, 1, 1): 0, (2, 2, 2, 2): 1}.get((i, rank[i], rank[k], k), 0) == 1), key=lambda k: k, default=0)

    c10_p001 = [0] * n
    for i in range(n):
        for k in range(n):
            if p00[k] == 1:
                c10_p001[i] += 1

    out = [2 if rank[i] == 1 else (c10_p001[i] == 0) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9996 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.7325) the top level holds 0.957 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(p00, __pos, rank) R2 0.7759
#   layer 0 MLP: reads rank[i], i, p00[i] (R2 0.5831) (re-encodes its inputs)
#   layer 1 head 0: reads p00[k], __pos[k], rank[k] (R2 0.9076) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry p00[k], k, rank[k]; output = f(a10_p00, rank) R2 0.9647
#   layer 1 MLP: reads c10_p000[i], rank[i] (R2 0.8324) (re-encodes its inputs)
#   readout: reads c10_p001[i], rank[i] (R2 0.9882) 
