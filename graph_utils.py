"""Deterministic graph subset selection and scalability limits for PyVis rendering."""

from dataclasses import dataclass
import math
import numbers

import numpy as np


MAX_GRAPH_NODES = 100
MAX_GRAPH_EDGES = 250


@dataclass(frozen=True)
class GraphSelection:
    """Deterministic subgraph selection and truncation metadata for visualization."""

    selected_nodes: tuple
    selected_edges: tuple
    total_nodes: int
    total_edges: int
    shown_nodes: int
    shown_edges: int
    nodes_truncated: bool
    edges_truncated: bool
    is_truncated: bool


class _UnionFind:
    """Deterministic union-find structure over 0..n-1."""

    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _validate_limit(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _validate_inputs(data, similarity_matrix, threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError("threshold must be a finite real number within [-1.0, 1.0].")
    threshold_val = float(threshold)
    if not math.isfinite(threshold_val) or threshold_val < -1.0 or threshold_val > 1.0:
        raise ValueError("threshold must be a finite real number within [-1.0, 1.0].")

    total_nodes = 0 if data is None else len(data)
    if total_nodes == 0:
        return 0, None, threshold_val

    if similarity_matrix is None:
        raise ValueError("similarity_matrix must not be None when data is non-empty.")

    sim_array = np.asarray(similarity_matrix, dtype=float)
    if sim_array.ndim != 2 or sim_array.shape != (total_nodes, total_nodes):
        raise ValueError(
            f"similarity_matrix shape {sim_array.shape} does not match expected ({total_nodes}, {total_nodes})."
        )
    if not np.isfinite(sim_array).all():
        raise ValueError("similarity_matrix must contain only finite numeric values.")

    return total_nodes, sim_array, threshold_val


def _extract_qualifying_edges(sim_array, total_nodes, threshold_val):
    if total_nodes < 2:
        return []
    row_idx, col_idx = np.triu_indices(total_nodes, k=1)
    scores = sim_array[row_idx, col_idx]
    mask = scores >= threshold_val
    return list(
        zip(
            row_idx[mask].tolist(),
            col_idx[mask].tolist(),
            scores[mask].tolist(),
        )
    )


def _select_nodes(total_nodes, all_edges, max_nodes):
    if total_nodes <= max_nodes:
        return list(range(total_nodes))

    uf = _UnionFind(total_nodes)
    degree = [0] * total_nodes
    max_incident = [-1.0] * total_nodes

    for u, v, score in all_edges:
        uf.union(u, v)
        degree[u] += 1
        degree[v] += 1
        if score > max_incident[u]:
            max_incident[u] = score
        if score > max_incident[v]:
            max_incident[v] = score

    comp_nodes = {}
    for idx in range(total_nodes):
        root = uf.find(idx)
        comp_nodes.setdefault(root, []).append(idx)

    comp_edges = {}
    for edge in all_edges:
        root = uf.find(edge[0])
        comp_edges.setdefault(root, []).append(edge)

    clusters = []
    singletons = []
    for root, nodes in comp_nodes.items():
        if len(nodes) >= 2:
            edges_in_comp = comp_edges[root]
            max_score = max(e[2] for e in edges_in_comp)
            mean_score = sum(e[2] for e in edges_in_comp) / len(edges_in_comp)
            clusters.append((len(nodes), max_score, mean_score, nodes[0], nodes, edges_in_comp))
        else:
            singletons.append(nodes[0])

    # Prioritize larger meaningful clusters, then stronger similarity relationships, then index.
    clusters.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    singletons.sort()

    selected_set = set()
    for _, _, _, _, nodes, edges_in_comp in clusters:
        remaining = max_nodes - len(selected_set)
        if remaining <= 0:
            break
        if len(nodes) <= remaining:
            selected_set.update(nodes)
            continue

        # Partially include a cluster via its strongest edges so connected pairs stay intact.
        sorted_edges = sorted(edges_in_comp, key=lambda e: (-e[2], e[0], e[1]))
        for u, v, _ in sorted_edges:
            needed = (0 if u in selected_set else 1) + (0 if v in selected_set else 1)
            if needed <= remaining:
                selected_set.add(u)
                selected_set.add(v)
                remaining -= needed
                if remaining == 0:
                    break

        if remaining > 0:
            fallback_nodes = sorted(
                (n for n in nodes if n not in selected_set),
                key=lambda n: (-max_incident[n], -degree[n], n),
            )
            selected_set.update(fallback_nodes[:remaining])
        break

    if len(selected_set) < max_nodes and singletons:
        remaining = max_nodes - len(selected_set)
        selected_set.update(singletons[:remaining])

    return sorted(selected_set)


def _select_edges(selected_nodes, all_edges, max_edges):
    if max_edges == 0 or not all_edges or len(selected_nodes) < 2:
        return []

    selected_set = set(selected_nodes)
    induced_edges = [
        (u, v, score)
        for u, v, score in all_edges
        if u in selected_set and v in selected_set
    ]
    if len(induced_edges) <= max_edges:
        return induced_edges

    # Preserve connectivity of selected clusters via maximum spanning forest, then strongest edges.
    node_to_pos = {node_id: pos for pos, node_id in enumerate(selected_nodes)}
    uf = _UnionFind(len(selected_nodes))
    sorted_by_strength = sorted(induced_edges, key=lambda e: (-e[2], e[0], e[1]))

    chosen_edges = []
    chosen_pairs = set()
    for u, v, score in sorted_by_strength:
        if uf.union(node_to_pos[u], node_to_pos[v]):
            chosen_edges.append((u, v, score))
            chosen_pairs.add((u, v))
            if len(chosen_edges) == max_edges:
                break

    if len(chosen_edges) < max_edges:
        for u, v, score in sorted_by_strength:
            if (u, v) not in chosen_pairs:
                chosen_edges.append((u, v, score))
                chosen_pairs.add((u, v))
                if len(chosen_edges) == max_edges:
                    break

    chosen_edges.sort(key=lambda e: (e[0], e[1]))
    return chosen_edges


def select_graph_subgraph(
    data,
    similarity_matrix,
    threshold,
    max_nodes=MAX_GRAPH_NODES,
    max_edges=MAX_GRAPH_EDGES,
):
    """Deterministically select a bounded node/edge subgraph for responsive rendering.

    Affects visualization only; underlying clustering, KPIs, and pair analyses are untouched.
    """
    node_limit = _validate_limit(max_nodes, "max_nodes", 1)
    edge_limit = _validate_limit(max_edges, "max_edges", 0)
    total_nodes, sim_array, threshold_val = _validate_inputs(data, similarity_matrix, threshold)

    if total_nodes == 0:
        return GraphSelection(
            selected_nodes=(),
            selected_edges=(),
            total_nodes=0,
            total_edges=0,
            shown_nodes=0,
            shown_edges=0,
            nodes_truncated=False,
            edges_truncated=False,
            is_truncated=False,
        )

    all_edges = _extract_qualifying_edges(sim_array, total_nodes, threshold_val)
    total_edges = len(all_edges)

    if total_nodes <= node_limit and total_edges <= edge_limit:
        selected_nodes = list(range(total_nodes))
        selected_edges = all_edges
    else:
        selected_nodes = _select_nodes(total_nodes, all_edges, node_limit)
        selected_edges = _select_edges(selected_nodes, all_edges, edge_limit)

    shown_nodes = len(selected_nodes)
    shown_edges = len(selected_edges)
    nodes_truncated = shown_nodes < total_nodes
    edges_truncated = shown_edges < total_edges

    return GraphSelection(
        selected_nodes=tuple(selected_nodes),
        selected_edges=tuple(selected_edges),
        total_nodes=total_nodes,
        total_edges=total_edges,
        shown_nodes=shown_nodes,
        shown_edges=shown_edges,
        nodes_truncated=nodes_truncated,
        edges_truncated=edges_truncated,
        is_truncated=nodes_truncated or edges_truncated,
    )
