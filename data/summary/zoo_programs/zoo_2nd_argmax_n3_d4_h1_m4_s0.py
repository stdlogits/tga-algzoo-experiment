def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00 = [0] * n
    for i in range(n):
        p00[i] = max((k for k in range(n) if rank[k] + i == 4 or (rank[k] == 0 and i < 2)), key=lambda k: k, default=0)

    c10_p000 = [0] * n
    for i in range(n):
        for k in range(n):
            if p00[k] == 0:
                c10_p000[i] += 1

    out = [2 if rank[i] == 1 else (c10_p000[i] > 0) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9994 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.7381) the top level holds 0.989 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(p00, __pos, rank) R2 0.7624
#   layer 0 MLP: reads rank[i], i, p00[i] (R2 0.5267) (re-encodes its inputs)
#   layer 1 head 0: reads rank[i], p00[i], rank[k], __pos[k] (R2 0.9094) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry p00[k], k, rank[k]; output = f(a10_p00, rank) R2 0.9343
#   layer 1 MLP: reads c10_p000[i], rank[i] (R2 0.8471) (re-encodes its inputs)
#   readout: reads c10_p000[i], rank[i] (R2 0.9702) 
