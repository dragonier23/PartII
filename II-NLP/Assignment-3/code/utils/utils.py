import numpy as np
from munkres import Munkres
from collections import Counter
from sklearn.metrics.cluster import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
)


def compute_cost(zt, zt_real):
    cost_mat = []  # np.zeros((len(np.unique(zt_real)), len(np.unique(zt))));
    K_use = max(len(np.unique(zt_real)), len(np.unique(zt)))
    for ii in range(K_use):  ## real
        cost_mat.append([])
        for jj in range(K_use):
            cost_mat[ii].append((np.abs((zt_real == ii) * 1 - (zt == jj) * 1)).sum())
    # print_matrix(cost_mat);

    m = Munkres()
    indexes = m.compute(cost_mat)

    total = 0
    for row, column in indexes:
        value = cost_mat[row][column]
        total += value
        # print(f'({row}, {column}) -> {value}')
    # print(f'total cost: {total}')
    return total, indexes


def euclidean_distance(A, B):
    assert A.shape == B.shape, "two matrices should have the same shape"
    return np.sqrt(np.sum((A - B) ** 2))


def difference(A, B):
    assert len(A) == len(B), "two hidden states set should have the same length"
    miss_sum = 0
    tot_num = 0
    for i in range(len(A)):
        assert len(A[i]) == len(B[i])
        miss_sum += np.sum(np.array(A[i]) != np.array(B[i]))
        tot_num += len(A[i])
    return miss_sum, tot_num


def kl_divergence(P, Q):
    assert P.shape == Q.shape, "two matrices should have the same shape"
    mask = (P != 0) & (Q != 0)
    filtered_P = P[mask]
    filtered_Q = Q[mask]
    return np.sum(filtered_P * np.log(filtered_P / filtered_Q))


def viterbi(observations, num_states, transition_prob, emission_prob):
    """Decode the most likely hidden-state sequence with NumPy arrays.

    We assume that transition_prob is a 2d array, of n+1 states by n+1 states 
    We further assume emission_prob is a 2d array of n states, and m possible observations

    """
    # the aim of viberti, again is to extract the highest probability path. 
    start_probs = transition_prob[0][1:]
    A = [row[1:] for row in transition_prob[1:]]

    # forward pass 
    delta = [[start_probs[j] * emission_prob[j][observations[0]] for j in range(num_states)]] # this will be an array of num_states x timesteps, and is the prob of getting to this state by the best possible way 
    prev = [] # this will be an array of num_states x Timesteps, specifying the best way to get to this thing

    for obs in observations[1:]: 
        tmp_prev = [] 
        tmp_delta = []
        for j in range(num_states):
            best_prob = float('-inf')
            best = None
            for i, prev_prob in enumerate(delta[-1]):
                prob = prev_prob * A[i][j]
                if prob > best_prob: 
                    best_prob = prob
                    best = i
            tmp_prev.append(best)
            tmp_delta.append(best_prob * emission_prob[j][obs])
        delta.append(tmp_delta)
        prev.append(tmp_prev)

    res = [max(range(num_states), key=lambda s: delta[-1][s])]
    for i in range(len(prev) -1, -1, -1): 
        res.append(prev[i][res[-1]])
    return list(reversed(res))


def set_print_options():
    np.set_printoptions(suppress=True, precision=4)
    np.set_printoptions(linewidth=180)
    np.set_printoptions(formatter={"int": "{:5d}".format})


def flatten(lists):
    return [element for l in lists for element in l]


def calculate_entropy(cluster):
    """Calculate the entropy of a clustering."""
    total_points = len(cluster)
    if total_points == 0:
        return 0
    label_counts = Counter(cluster)
    probabilities = [count / total_points for count in label_counts.values()]
    entropy = -sum(p * np.log2(p) for p in probabilities)
    return entropy


def calculate_mutual_information(U, V):
    """Calculate the mutual information between two clusterings."""
    if len(U) != len(V):
        raise ValueError("clusterings must contain the same number of points")
    total_points = len(U)
    mutual_info = 0
    U_labels, V_labels = set(U), set(V)
    pu = {}
    pv = {}
    puv = {}
    for i in range(total_points):
        if U[i] not in pu:
            pu[U[i]] = 1
        else:
            pu[U[i]] += 1
        if V[i] not in pv:
            pv[V[i]] = 1
        else:
            pv[V[i]] += 1
        if (U[i], V[i]) not in puv:
            puv[U[i], V[i]] = 1
        else:
            puv[U[i], V[i]] += 1

    for u in U_labels:
        for v in V_labels:
            if (u, v) not in puv:
                continue
            p_u = pu[u] / total_points
            p_v = pv[v] / total_points
            p_uv = puv[u, v] / total_points
            mutual_info += p_uv * np.log2(p_uv / (p_u * p_v))
    return mutual_info


def calculate_variation_of_information(U, V):
    """Calculate the variation of information between two clusterings."""
    entropy_U = calculate_entropy(U)
    entropy_V = calculate_entropy(V)
    mutual_information = calculate_mutual_information(U, V)
    variation_of_information = entropy_U + entropy_V - 2 * mutual_information
    normalizer = entropy_U + entropy_V
    normalized_vi = 0.0 if normalizer == 0 else variation_of_information / normalizer
    return variation_of_information, normalized_vi


def calculate_v_measure(true_labels, predicted_labels):
    homo_score = homogeneity_score(true_labels, predicted_labels)
    comp_score = completeness_score(true_labels, predicted_labels)
    v_score = v_measure_score(true_labels, predicted_labels)
    return homo_score, comp_score, v_score
