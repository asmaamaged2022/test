import matplotlib.pyplot as plt
import pandas as pd

def plot_algorithm_comparison(
    summary_df,
    graph_name,
    metric
):

    configurations = [
        ("Backtracking", "Exact"),
        ("Genetic", "GA_Baseline"),
        ("Memetic", "MA_Baseline")
    ]

    labels = []
    values = []

    for algorithm, configuration in configurations:

        selected = summary_df[
            (summary_df["graph"] == graph_name)
            & (summary_df["algorithm"] == algorithm)
            & (summary_df["configuration"] == configuration)
        ]

        if not selected.empty:

            value = selected.iloc[0][metric]

            if value is not None:

                labels.append(algorithm)

                values.append(value)

    if not values:
        return None

    figure, axis = plt.subplots(figsize=(8, 4))

    axis.bar(labels, values)

    axis.set_title(
        f"{metric.replace('_', ' ').title()} Comparison - {graph_name}"
    )

    axis.set_ylabel(
        metric.replace("_", " ").title()
    )

    axis.set_xlabel("Algorithm")

    figure.tight_layout()

    return figure

def plot_parameter_tuning(
    summary_df,
    algorithm,
    graph_name,
    metric="average_time",
    custom_result=None
):

    if algorithm == "Genetic":

        configurations = [
            "GA_Baseline",
            "GA_Population_60",
            "GA_Mutation_10",
            "GA_Generations_200"
        ]

    elif algorithm == "Memetic":

        configurations = [
            "MA_Baseline",
            "MA_Population_60",
            "MA_Mutation_10",
            "MA_Local_Search_10"
        ]

    else:

        raise ValueError(
            "Parameter tuning is available for GA and MA."
        )

    selected = summary_df[
        (summary_df["graph"] == graph_name)
        & (summary_df["algorithm"] == algorithm)
        & (summary_df["configuration"].isin(configurations))
    ].copy()

    if selected.empty:
        return None

    selected = (
        selected.set_index("configuration")
        .reindex(configurations)
        .dropna(subset=[metric])
        .reset_index()
    )

    labels = selected["configuration"].tolist()
    values = selected[metric].tolist()

    # Add the latest custom experiment to the chart
    if (
        custom_result is not None
        and custom_result["graph"] == graph_name
        and custom_result["algorithm"] == algorithm
    ):

        custom_value = custom_result.get(metric)

        if custom_value is not None and pd.notna(custom_value):

            labels.append(custom_result["label"])
            values.append(custom_value)

    if not values:
        return None

    figure, axis = plt.subplots(figsize=(10, 4))

    axis.bar(labels, values)

    axis.set_title(
        f"{algorithm} Parameter Tuning - {graph_name}"
    )

    axis.set_ylabel(
        metric.replace("_", " ").title()
    )

    axis.set_xlabel("Configuration")

    axis.tick_params(
        axis="x",
        rotation=20
    )

    figure.tight_layout()

    return figure

def plot_generation_progress(generation_history, algorithm_name):
    if not generation_history:
        return None

    history_df = pd.DataFrame(generation_history)
    required = {"generation", "best_conflicts"}
    if not required.issubset(history_df.columns):
        return None

    figure, axis = plt.subplots(figsize=(9, 4))

    if "k" in history_df.columns:
        for k_value, group in history_df.groupby("k", sort=True):
            axis.plot(
                group["generation"],
                group["best_conflicts"],
                marker="o",
                markersize=3,
                label=f"k = {k_value}"
            )
        axis.legend(title="Colors tested")
    else:
        axis.plot(
            history_df["generation"],
            history_df["best_conflicts"],
            marker="o",
            markersize=3
        )

    axis.set_title(f"{algorithm_name} Generation Progress")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Best Fitness (Number of Conflicts)")
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure
