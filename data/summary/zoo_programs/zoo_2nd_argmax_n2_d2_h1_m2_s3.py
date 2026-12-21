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

# second_argmax_n2: agreement with the model 0.9995 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k] (R2 0.7475) the top level holds 0.953 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.2784
#   layer 0 MLP: reads i, rank[i] (R2 0.8141) (re-encodes its inputs)
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.5867) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank) R2 0.8487
#   layer 1 MLP: reads rank[i] (R2 0.5166) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.9933) 
