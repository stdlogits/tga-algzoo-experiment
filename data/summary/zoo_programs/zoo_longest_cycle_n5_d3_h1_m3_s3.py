def longest_cycle_n5(x):
    n = len(x)

    # layer 0 · attention: 0.18 of each node's weight on its successor x[i], 0.16 on its predecessors
    # layer 0 passes on x2 and indeg: sufficiency 0.898 (position and node alone 0.713)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    to_fixed = [x2[i] == x[i] and x[i] != i for i in range(n)]

    far = [x2[i] != i and x2[i] != x[i] for i in range(n)]

    to_last2 = [x2[i] == n - 1 for i in range(n)]

    to_last = [x[i] == n - 1 for i in range(n)]

    fixed = [x[i] == i for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 1.08 of 1.61); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 0.892 of inputs, this tree on 0.888
    n_to_fixed = sum(to_fixed)
    n_far = sum(far)
    n_to_last2 = sum(to_last2)
    n_to_last = sum(to_last)
    n_fixed = sum(fixed)
    if n_to_fixed >= 1:
        if n_to_fixed >= 2:
            return 0
        else:
            if n_far >= 2:
                return 0
            else:
                if n_fixed >= 3:
                    return 0
                else:
                    if n_to_last2 >= 1:
                        if n_to_last2 >= 2:
                            if n_to_last >= 2:
                                return 0
                            else:
                                return 1
                        else:
                            return 1
                    else:
                        return 0
    else:
        if n_far >= 4:
            if n_to_last >= 1:
                if n_far >= 5:
                    return 2
                else:
                    if n_to_last2 >= 2:
                        return 2
                    else:
                        if n_to_last >= 2:
                            return 2
                        else:
                            return 1
            else:
                return 1
        else:
            if n_fixed >= 2:
                if n_to_last2 >= 2:
                    return 1
                else:
                    if n_to_last >= 2:
                        return 1
                    else:
                        return 0
            else:
                if n_to_last2 >= 2:
                    return 1
                else:
                    if n_to_last >= 1:
                        if n_far >= 3:
                            return 2
                        else:
                            if n_to_last2 >= 1:
                                return 1
                            else:
                                return 2
                    else:
                        return 1
