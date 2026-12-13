import networkx as nx


def create_graph(vertices, edges):
    # Remove duplicate vertices while preserving order
    vertices = list(dict.fromkeys(vertices))

    if not vertices:
        raise ValueError("Graph must contain at least one vertex.")

    graph = nx.Graph()
    graph.add_nodes_from(vertices)

    for u, v in edges:
        if u not in graph or v not in graph:
            raise ValueError(
                f"Edge ({u}, {v}) refers to an unknown vertex."
            )

        if u == v:
            raise ValueError(
                f"Self-loop detected at vertex {u}."
            )

        graph.add_edge(u, v)

    validate_graph(graph)
    return graph


def validate_graph(graph):
    if not isinstance(graph, nx.Graph):
        raise TypeError("Input must be a NetworkX graph.")

    if graph.is_directed():
        raise ValueError("Only undirected graphs are supported.")

    if graph.number_of_nodes() == 0:
        raise ValueError("Graph cannot be empty.")

    if nx.number_of_selfloops(graph) > 0:
        raise ValueError("Self-loops are not allowed.")

    return True


def get_graph_info(graph):
    validate_graph(graph)

    return {
        "vertices": list(graph.nodes()),
        "edges": list(graph.edges()),
        "number_of_vertices": graph.number_of_nodes(),
        "number_of_edges": graph.number_of_edges(),
        "degrees": dict(graph.degree())
    }


def count_conflicts(graph, coloring):
    # Check only edges whose endpoints have assigned colors
    return sum(
        1
        for u, v in graph.edges()
        if (
            u in coloring
            and v in coloring
            and coloring[u] == coloring[v]
        )
    )


def is_valid_coloring(graph, coloring):
    if set(coloring.keys()) != set(graph.nodes()):
        return False

    return count_conflicts(graph, coloring) == 0


def get_number_of_colors(coloring):
    return len(set(coloring.values()))