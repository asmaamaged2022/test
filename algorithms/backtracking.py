import time
from core.graph_utils import validate_graph

# Optimized internal implementation
def _backtrack_fast(
    vertices,
    neighbors,
    degrees,
    coloring,
    number_of_colors,
    stats
):
    if len(coloring) == len(vertices):  # goal state 
        return True

    best_vertex = None
    best_saturation = -1
    best_degree = -1

    # DSATUR vertex selection
    for vertex in vertices:
        if vertex in coloring:
            continue

        neighbor_colors = {
            coloring[neighbor]
            for neighbor in neighbors[vertex]
            if neighbor in coloring
        }

        saturation = len(neighbor_colors)
        degree = degrees[vertex]

        if (
            saturation > best_saturation
            or (
                saturation == best_saturation
                and degree > best_degree
            )
        ):
            best_vertex = vertex
            best_saturation = saturation
            best_degree = degree

    if best_vertex is None:  # if all vertices coloring
        return True

    # Check colors using precomputed neighbors
    used_colors = {
        coloring[neighbor]
        for neighbor in neighbors[best_vertex]
        if neighbor in coloring
    }

    for color in range(number_of_colors):  # 0 , 1 , 2
        stats["attempts"] += 1

        if color in used_colors:
            continue

        coloring[best_vertex] = color

        if _backtrack_fast(
            vertices,
            neighbors,
            degrees,
            coloring,
            number_of_colors,
            stats
        ):
            return True

        del coloring[best_vertex]
        stats["backtracks"] += 1

    return False  #Deed end


def _greedy_clique_lower_bound(graph):
    vertices = sorted(
        graph.nodes(),
        key=lambda vertex: graph.degree(vertex),
        reverse=True
    )

    clique = []

    for vertex in vertices:
        if all(
            graph.has_edge(vertex, member)
            for member in clique
        ):
            clique.append(vertex)

    return max(1, len(clique))


def solve_backtracking(graph):
    start_time = time.perf_counter()

    validate_graph(graph)

    vertices = list(graph.nodes())

    number_of_vertices = len(vertices)

    # Precompute graph information once
    neighbors = {
        vertex: tuple(graph.neighbors(vertex))
        for vertex in vertices
    }

    degrees = {
        vertex: len(neighbors[vertex])
        for vertex in vertices
    }

    total_attempts = 0
    total_backtracks = 0

    # Start from a mathematically valid lower bound
    lower_bound = _greedy_clique_lower_bound(graph)

    for k in range(
        lower_bound,
        number_of_vertices + 1
    ):
        coloring = {} # current state list (SL from lecture)
        # recursion save the state of search previous (new state list & search previous)

        stats = {
            "attempts": 0,
            "backtracks": 0
        }

        found = _backtrack_fast(
            vertices,
            neighbors,
            degrees,
            coloring,
            k,
            stats
        )

        total_attempts += stats["attempts"]
        total_backtracks += stats["backtracks"]

        if found:
            return {
                "coloring": coloring.copy(),
                "success": True,
                "fallback_used": False,
                "colors_used": len(set(coloring.values())),
                "k_tested": k,
                "attempts": total_attempts,
                "backtracks": total_backtracks,
                "execution_time": (
                    time.perf_counter() - start_time
                )
            }

    return {
        "coloring": {},
        "success": False,
        "fallback_used": False,
        "colors_used": 0,
        "k_tested": number_of_vertices,
        "attempts": total_attempts,
        "backtracks": total_backtracks,
        "execution_time": time.perf_counter() - start_time
    }
