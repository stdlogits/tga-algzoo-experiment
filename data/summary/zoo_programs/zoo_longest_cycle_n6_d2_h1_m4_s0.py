def longest_cycle_n6(x):
    n = len(x)

    # layer 0 · attention: 0.20 of each node's weight on its successor x[i], 0.15 on its predecessors
    # layer 0 passes on x2 and indeg: sufficiency 0.951 (position and node alone 0.880)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    to_fixed = [x2[i] == x[i] and x[i] != i for i in range(n)]

    fixed = [x[i] == i for i in range(n)]

    meets_last = [x2[i] == x2[n - 1] for i in range(n)]

    to_last = [x[i] == n - 1 for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 1.69 of 1.79); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 0.901 of inputs, this tree on 0.900
    n_to_fixed = sum(to_fixed)
    n_fixed = sum(fixed)
    n_meets_last = sum(meets_last)
    n_to_last = sum(to_last)
    if n_fixed >= 1:
        if n_to_fixed >= 1:
            return 0
        else:
            if n_fixed >= 2:
                return 0
            else:
                if n_meets_last >= 2:
                    return 1
                else:
                    if n_to_last >= 2:
                        return 1
                    else:
                        return 0
    else:
        return 1
