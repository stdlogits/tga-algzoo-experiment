def longest_cycle_n4(x):
    n = len(x)

    # layer 0 · attention: 0.32 of each node's weight on its successor x[i], 0.28 on its predecessors
    # layer 0 passes on x2: sufficiency 0.590 (position and node alone 0.457)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    to_fixed = [x2[i] == x[i] and x[i] != i for i in range(n)]

    cycle2 = [x2[i] == i and x[i] != i for i in range(n)]

    fixed = [x[i] == i for i in range(n)]

    to_last2 = [x2[i] == n - 1 for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 0.93 of 1.39); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 0.926 of inputs, this tree on 0.918
    n_to_fixed = sum(to_fixed)
    n_cycle2 = sum(cycle2)
    n_fixed = sum(fixed)
    n_to_last2 = sum(to_last2)
    if n_to_fixed >= 1:
        if n_cycle2 >= 2:
            return 1
        else:
            return 0
    else:
        if n_cycle2 >= 2:
            return 1
        else:
            if n_to_last2 >= 1:
                if n_fixed >= 1:
                    return 1
                else:
                    return 2
            else:
                return 1
