import matplotlib.pyplot as plt
import networkx as nx


def draw_graph(graph, coloring=None):
    figure, axis = plt.subplots(figsize=(8, 6))
    positions = nx.spring_layout(
        graph,
        seed=42
    )

    palette = list(plt.cm.tab10.colors) + list(plt.cm.tab20b.colors)

    if coloring:
        node_colors = []

        for vertex in graph.nodes():
            color_index = coloring.get(vertex, -1)
            if color_index < 0:
                node_colors.append("lightgray")
            else:
                node_colors.append(
                    palette[color_index % len(palette)]
                )

    else:
        node_colors = [
            "lightblue"
            for _ in graph.nodes()
        ]

    nx.draw_networkx(
        graph,
        positions,
        ax=axis,
        with_labels=True,
        node_color=node_colors,
        node_size=900,
        font_size=11,
        font_weight="bold",
        edge_color="gray",
        width=1.8
    )

    axis.set_title("Graph Coloring Visualization")
    axis.axis("off")
    figure.tight_layout()

    return figure