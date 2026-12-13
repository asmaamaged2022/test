import os

import networkx as nx
import pandas as pd

from algorithms.backtracking import solve_backtracking
from algorithms.genetic import solve_genetic
from algorithms.memetic import solve_memetic


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

NUMBER_OF_TRIALS = 3


# ==========================================
# COMPARISON TEST GRAPHS
# ==========================================

def create_test_graphs():

    graphs = {
        # Original graphs
        "Path_10": nx.path_graph(10),

        "Cycle_11": nx.cycle_graph(11),

        "Complete_6": nx.complete_graph(6),

        "Bipartite_5_5": nx.complete_bipartite_graph(5, 5),

        "Random_Sparse_12": nx.gnp_random_graph(
            12, 0.25, seed=10
        ),

        "Random_Dense_12": nx.gnp_random_graph(
            12, 0.55, seed=20
        ),

        # New graphs (8 - 15 vertices)
        "Cycle_8": nx.cycle_graph(8),

        "Wheel_8": nx.wheel_graph(8),

        "Petersen_10": nx.petersen_graph(),

        "Pentagonal_Prism": nx.circular_ladder_graph(5),

        "Grid_3x4": nx.convert_node_labels_to_integers(
            nx.grid_2d_graph(3, 4)
        ),

        "Bipartite_4_5": nx.complete_bipartite_graph(4, 5),

        "Chorded_Cycle_12": nx.cycle_graph(12),

        "Grid_3x5": nx.convert_node_labels_to_integers(
            nx.grid_2d_graph(3, 5)
        )
    }

    # Add extra edges to the 12-vertex cycle
    chorded_cycle = graphs["Chorded_Cycle_12"]

    chorded_cycle.add_edges_from(
        (i, i + 6)
        for i in range(6)
    )

    # Rename all vertices to V1, V2, V3, ...
    renamed_graphs = {}

    for graph_name, graph in graphs.items():

        mapping = {
            node: f"V{index + 1}"
            for index, node in enumerate(graph.nodes())
        }

        renamed_graphs[graph_name] = nx.relabel_nodes(
            graph, mapping
        )

    return renamed_graphs


# ==========================================
# GENETIC ALGORITHM CONFIGURATIONS
# ==========================================

GA_CONFIGS = {
    "GA_Baseline": {
        "population_size": 30,
        "generations": 100,
        "mutation_rate": 0.05
    },

    "GA_Population_60": {
        "population_size": 60,
        "generations": 100,
        "mutation_rate": 0.05
    },

    "GA_Mutation_10": {
        "population_size": 30,
        "generations": 100,
        "mutation_rate": 0.10
    },

    "GA_Generations_200": {
        "population_size": 30,
        "generations": 200,
        "mutation_rate": 0.05
    }
}


# ==========================================
# MEMETIC ALGORITHM CONFIGURATIONS
# ==========================================

MA_CONFIGS = {
    "MA_Baseline": {
        "population_size": 30,
        "generations": 100,
        "mutation_rate": 0.05,
        "local_search_steps": 5
    },

    "MA_Population_60": {
        "population_size": 60,
        "generations": 100,
        "mutation_rate": 0.05,
        "local_search_steps": 5
    },

    "MA_Mutation_10": {
        "population_size": 30,
        "generations": 100,
        "mutation_rate": 0.10,
        "local_search_steps": 5
    },

    "MA_Local_Search_10": {
        "population_size": 30,
        "generations": 100,
        "mutation_rate": 0.05,
        "local_search_steps": 10
    }
}


# ==========================================
# EVALUATE COLORING
# ==========================================

def evaluate_coloring(graph, coloring):

    complete = (
        set(coloring.keys()) == set(graph.nodes())
    )

    conflicts = sum(
        1
        for u, v in graph.edges()
        if (
            u in coloring
            and v in coloring
            and coloring[u] == coloring[v]
        )
    )

    valid = complete and conflicts == 0

    return {
        "valid": valid,
        "conflicts": conflicts,
        "colors_used": len(set(coloring.values()))
    }


# ==========================================
# RUN ONE EXPERIMENT
# ==========================================

def run_one_experiment(
    graph,
    graph_name,
    algorithm_name,
    config_name,
    config,
    trial,
    optimal_colors
):

    if algorithm_name == "Genetic":

        result = solve_genetic(
            graph,
            population_size=config["population_size"],
            generations=config["generations"],
            mutation_rate=config["mutation_rate"],
            seed=config["seed"]
        )

    elif algorithm_name == "Memetic":

        result = solve_memetic(
            graph,
            population_size=config["population_size"],
            generations=config["generations"],
            mutation_rate=config["mutation_rate"],
            local_search_steps=config["local_search_steps"],
            seed=config["seed"]
        )

    else:
        raise ValueError("Unknown algorithm.")

    coloring = result.get("coloring", {})

    evaluation = evaluate_coloring(
        graph, coloring
    )

    valid = evaluation["valid"]

    # A successful run must find a valid solution itself.
    success = result["success"] and valid

    optimal_found = (
        success
        and evaluation["colors_used"] == optimal_colors
    )

    # Do not include fallback solutions in discovered-solution metrics.
    colors_found = (
        evaluation["colors_used"] if success else None
    )

    conflicts_found = (
        evaluation["conflicts"] if success else None
    )

    optimality_gap = (
        evaluation["colors_used"] - optimal_colors
        if success else None
    )

    return {
        "graph": graph_name,
        "vertices": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),

        "algorithm": algorithm_name,
        "configuration": config_name,
        "trial": trial,

        "success": success,
        "fallback_used": result["fallback_used"],
        "valid": valid,

        "conflicts": evaluation["conflicts"],
        "colors_used": evaluation["colors_used"],

        "colors_found": colors_found,
        "conflicts_found": conflicts_found,

        "optimal_colors": optimal_colors,
        "optimal_found": optimal_found,
        "optimality_gap": optimality_gap,

        "execution_time": result["execution_time"],
        "attempts": result["attempts"],

        "population_size": config["population_size"],
        "generations": config["generations"],
        "mutation_rate": config["mutation_rate"],

        "local_search_steps": config.get(
            "local_search_steps", 0
        )
    }


# ==========================================
# RUN ALL EXPERIMENTS
# ==========================================

def run_experiments():

    graphs = create_test_graphs()

    all_results = []

    for graph_name, graph in graphs.items():

        # Backtracking provides the exact reference solution.
        bt_result = solve_backtracking(graph)

        if not bt_result["success"]:
            raise RuntimeError(
                f"Backtracking failed on {graph_name}."
            )

        optimal_colors = bt_result["colors_used"]

        bt_evaluation = evaluate_coloring(
            graph, bt_result["coloring"]
        )

        bt_valid = bt_evaluation["valid"]

        all_results.append({
            "graph": graph_name,
            "vertices": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),

            "algorithm": "Backtracking",
            "configuration": "Exact",
            "trial": 1,

            "success": bt_valid,
            "fallback_used": False,
            "valid": bt_valid,

            "conflicts": bt_evaluation["conflicts"],
            "colors_used": bt_evaluation["colors_used"],

            "colors_found": (
                bt_evaluation["colors_used"]
                if bt_valid else None
            ),

            "conflicts_found": (
                bt_evaluation["conflicts"]
                if bt_valid else None
            ),

            "optimal_colors": optimal_colors,
            "optimal_found": bt_valid,
            "optimality_gap": 0 if bt_valid else None,

            "execution_time": bt_result["execution_time"],
            "attempts": bt_result["attempts"],

            "population_size": None,
            "generations": None,
            "mutation_rate": None,
            "local_search_steps": 0
        })

        # Genetic Algorithm experiments.
        for config_index, (config_name, base_config) in enumerate(
            GA_CONFIGS.items()
        ):

            for trial in range(1, NUMBER_OF_TRIALS + 1):

                config = base_config.copy()

                config["seed"] = (
                    1000 + trial + config_index * 100
                )

                record = run_one_experiment(
                    graph,
                    graph_name,
                    "Genetic",
                    config_name,
                    config,
                    trial,
                    optimal_colors
                )

                all_results.append(record)

        # Memetic Algorithm experiments.
        for config_index, (config_name, base_config) in enumerate(
            MA_CONFIGS.items()
        ):

            for trial in range(1, NUMBER_OF_TRIALS + 1):

                config = base_config.copy()

                config["seed"] = (
                    2000 + trial + config_index * 100
                )

                record = run_one_experiment(
                    graph,
                    graph_name,
                    "Memetic",
                    config_name,
                    config,
                    trial,
                    optimal_colors
                )

                all_results.append(record)

    # Convert results to DataFrame.
    results_df = pd.DataFrame(all_results)

    # Create comparison summary.
    summary_df = (
        results_df
        .groupby(
            ["graph", "algorithm", "configuration"],
            as_index=False
        )
        .agg(
            average_colors=("colors_found", "mean"),

            average_time=("execution_time", "mean"),

            time_std=("execution_time", "std"),

            average_conflicts=("conflicts_found", "mean"),

            successful_runs=("success", "sum"),

            valid_runs=("valid", "sum"),

            optimal_runs=("optimal_found", "sum"),

            total_runs=("valid", "count"),

            average_optimality_gap=("optimality_gap", "mean")
        )
    )

    summary_df["success_rate"] = (
        summary_df["successful_runs"]
        / summary_df["total_runs"]
    ) * 100

    summary_df["valid_rate"] = (
        summary_df["valid_runs"]
        / summary_df["total_runs"]
    ) * 100

    summary_df["optimal_rate"] = (
        summary_df["optimal_runs"]
        / summary_df["total_runs"]
    ) * 100

    # Save results.
    results_folder = os.path.join(
        PROJECT_ROOT, "results"
    )

    os.makedirs(
        results_folder,
        exist_ok=True
    )

    results_df.to_csv(
        os.path.join(
            results_folder,
            "detailed_results.csv"
        ),
        index=False
    )

    summary_df.to_csv(
        os.path.join(
            results_folder,
            "comparison_summary.csv"
        ),
        index=False
    )

    return results_df, summary_df


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    run_experiments()