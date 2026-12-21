def argmedian_n11(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [{0: 8, 1: 8, 2: 4, 3: 0, 4: 10, 5: 10, 6: 10, 7: 0, 8: 4, 9: 8, 10: 8}.get(rank[i], 0) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n11: agreement with the model 0.6421 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.8934) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(__pos, rank) R2 0.9182
#   layer 1 head 0: reads rank[i], __pos[k], rank[k] (R2 0.7903) the top level holds 0.996 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(rank, a10_rank) R2 0.8912
#   readout: reads rank[i] (R2 0.7457) 
