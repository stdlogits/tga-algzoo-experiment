def second_argmax_n2(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [n - 1 - rank[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n2: agreement with the model 1.0000 (exact)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k] (R2 0.3285) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], x[k]; output = f(rank, __pos) R2 0.0386
#   layer 0 MLP: reads p00_rank0[i], i (R2 0.7701) (re-encodes its inputs)
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.2008) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry p00_rank0[k], k; output = f(rank) R2 0.9313
#   layer 1 MLP: reads rank[i] (R2 0.9441) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.9976) 
