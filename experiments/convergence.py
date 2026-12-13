import os
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.ticker import MaxNLocator

from algorithms.genetic import solve_genetic
from algorithms.memetic import solve_memetic
from experiments.compare_algorithms import (
    PROJECT_ROOT, GA_CONFIGS, MA_CONFIGS, create_test_graphs
)

RESULTS = os.path.join(PROJECT_ROOT, "results")


def main():
    graphs = create_test_graphs()

    # A larger graph, only to make the convergence easier to see
    graphs["Random_30"] = nx.gnp_random_graph(30, 0.3, seed=1)

    # Same baseline settings and first-trial seeds as compare_algorithms.py
    runs = [
        ("GA", solve_genetic, GA_CONFIGS["GA_Baseline"], 1001),
        ("MA", solve_memetic, MA_CONFIGS["MA_Baseline"], 2001),
    ]

    all_rows = []

    for name in ["Petersen_10", "Wheel_8", "Random_Dense_12", "Random_30"]:

        figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

        for axis, (label, solve, config, seed) in zip(axes, runs):

            result = solve(graphs[name], seed=seed, **config)
            history = pd.DataFrame(result["generation_history"])

            # One line for every number of colours (k) that was tried
            for k, part in history.groupby("k"):
                axis.plot(
                    part["generation"], part["best_conflicts"],
                    marker="o", markersize=3, label=f"k = {k}"
                )

            axis.set_title(f"{label} - {name}")
            axis.set_xlabel("Generation")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=0.3)
            axis.legend()

            all_rows += [
                {"graph": name, "algorithm": label, **row}
                for row in result["generation_history"]
            ]

        axes[0].set_ylabel("Best fitness (conflicts)")
        figure.tight_layout()
        figure.savefig(
            os.path.join(RESULTS, f"convergence_{name}.png"), dpi=200
        )
        plt.close(figure)

    pd.DataFrame(all_rows).to_csv(
        os.path.join(RESULTS, "generation_history.csv"), index=False
    )
    print("Saved the plots in the results folder.")


if __name__ == "__main__":
    main()