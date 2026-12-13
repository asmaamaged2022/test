import os
import json

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from core.graph_utils import create_graph
from core.metrics import evaluate_coloring

from algorithms.backtracking import solve_backtracking
from algorithms.genetic import solve_genetic
from algorithms.memetic import solve_memetic

from visualization.graph_draw import draw_graph

from visualization.charts import (
    plot_algorithm_comparison,
    plot_generation_progress
)

from experiments.compare_algorithms import (
    run_experiments,
    create_test_graphs
)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Graph Coloring Solver",
    page_icon="🎨",
    layout="wide"
)


# --------------------------------
# CUSTOM APPLICATION THEME
# --------------------------------

st.markdown("""
<style>

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F3F5EF !important;
    color: #344D46 !important;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background-color: #F3F5EF !important;
    border-bottom: 1px solid #DCE5DA;
}

header[data-testid="stHeader"] * {
    color: #344D46 !important;
}

section[data-testid="stSidebar"] {
    background-color: #E5EDE5 !important;
    border-right: 1px solid #D5E1D5;
}

section[data-testid="stSidebar"] span {
    color: #344D46 !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #526C60 !important;
}

h1 {
    color: #315F55 !important;
    font-weight: 750 !important;
}

h2, h3 {
    color: #3F7569 !important;
    font-weight: 650 !important;
}

p {
    color: #52665B;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE7DC !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 3px 10px rgba(52, 77, 70, 0.05);
}

div[data-testid="stMetric"] label {
    color: #718579 !important;
}

div[data-testid="stMetricValue"] {
    color: #39776B !important;
    font-weight: 700 !important;
}

.stButton > button,
.stButton > button[kind="primary"],
.stButton > button[kind="secondary"] {
    background-color: #82AA96 !important;
    color: #FFFFFF !important;
    border: 1px solid #82AA96 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

.stButton > button:hover {
    background-color: #A3C3AF !important;
    border-color: #A3C3AF !important;
    color: #233C32 !important;
}

.stButton > button p {
    color: inherit !important;
}

.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #344D46 !important;
    border: 1px solid #CBDCCF !important;
    border-radius: 9px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #4F897D !important;
    box-shadow: 0 0 0 1px #4F897D !important;
}

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #CBDCCF !important;
    border-radius: 9px !important;
}

div[data-baseweb="select"] span {
    color: #344D46 !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

div[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

ul[role="listbox"] {
    background-color: #FFFFFF !important;
}

li[role="option"] {
    background-color: #FFFFFF !important;
    color: #344D46 !important;
}

li[role="option"]:hover {
    background-color: #E5F0E8 !important;
}

li[aria-selected="true"] {
    background-color: #DCE9DF !important;
    color: #315F55 !important;
}

div[data-testid="stSlider"] {
    color: #4F897D !important;
}

div[data-testid="stAlert"] p {
    color: #FFFFFF !important;
}

div[data-testid="stAlert"] {
    background-color: #82AA96 !important;
    border: 1px solid #82AA96 !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

div[data-testid="stDataFrame"] {
    background-color: #F5F1E8 !important;
    border: 1px solid #D9E1D7 !important;
    border-radius: 12px !important;
    overflow: hidden;
}

div[data-testid="stDataFrame"] canvas {
    background-color: #F5F1E8 !important;
}

div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE7DC !important;
    border-radius: 12px !important;
}

.stDownloadButton > button {
    background-color: #DCE9DF !important;
    color: #315F55 !important;
    border: 1px solid #C6DCCB !important;
    border-radius: 9px !important;
}

hr {
    border-color: #DCE5DA !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_FOLDER = os.path.join(
    PROJECT_ROOT,
    "data"
)

RESULTS_FOLDER = os.path.join(
    PROJECT_ROOT,
    "results"
)

SAMPLE_FILE = os.path.join(
    DATA_FOLDER,
    "sample_graphs.json"
)

SUMMARY_FILE = os.path.join(
    RESULTS_FOLDER,
    "comparison_summary.csv"
)

DETAILS_FILE = os.path.join(
    RESULTS_FOLDER,
    "detailed_results.csv"
)


# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("🎨 Graph Coloring Problem Solver")

st.write(
    "Solve graph coloring problems using "
    "Backtracking, Genetic Algorithm, and "
    "Memetic Algorithm."
)

st.caption(
    "An AI optimization project comparing "
    "exact and evolutionary search algorithms."
)


# --------------------------------
# NAVIGATION
# --------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Graph Solver",
        "Experiments & Comparison"
    ]
)


# ================================================
# PAGE 1: GRAPH SOLVER
# ================================================

if page == "Graph Solver":

    st.sidebar.header("Graph Input")

    input_method = st.sidebar.radio(
        "Choose input method",
        [
            "Manual Input",
            "Sample Graph"
        ]
    )

    # --------------------------------
    # MANUAL INPUT
    # --------------------------------

    if input_method == "Manual Input":

        vertices_text = st.sidebar.text_input(
            "Vertices (comma separated)",
            value="A, B, C, D"
        )

        edges_text = st.sidebar.text_area(
            "Edges (one edge per line)",
            value="A,B\nA,C\nB,C\nC,D"
        )

        vertices = [
            vertex.strip()
            for vertex in vertices_text.split(",")
            if vertex.strip()
        ]

        edges = []

        invalid_edge = False

        for line in edges_text.splitlines():

            line = line.strip()

            if not line:
                continue

            parts = [
                part.strip()
                for part in line.split(",")
            ]

            if len(parts) != 2 or not all(parts):

                st.sidebar.error(
                    f"Invalid edge format: {line}. Use A,B."
                )

                invalid_edge = True
                break

            edges.append(tuple(parts))

        if invalid_edge:
            st.stop()

    # --------------------------------
    # SAMPLE GRAPH
    # --------------------------------

    else:

        if not os.path.exists(SAMPLE_FILE):

            st.error(
                "Sample graphs file was not found."
            )

            st.stop()

        with open(
            SAMPLE_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            samples = json.load(file)

        if not samples:

            st.error(
                "No sample graphs are available."
            )

            st.stop()

        selected_sample = st.sidebar.selectbox(
            "Select a sample graph",
            list(samples.keys())
        )

        vertices = samples[selected_sample]["vertices"]

        edges = [
            tuple(edge)
            for edge in samples[selected_sample]["edges"]
        ]

    # --------------------------------
    # CREATE GRAPH
    # --------------------------------

    try:

        graph = create_graph(
            vertices,
            edges
        )

    except (ValueError, TypeError) as error:

        st.error(str(error))
        st.stop()

    # --------------------------------
    # GRAPH INFORMATION
    # --------------------------------

    st.header("Graph Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Vertices",
        graph.number_of_nodes()
    )

    col2.metric(
        "Edges",
        graph.number_of_edges()
    )

    average_degree = (
        sum(dict(graph.degree()).values())
        / graph.number_of_nodes()
    )

    col3.metric(
        "Average Degree",
        round(average_degree, 2)
    )

    st.subheader("Original Graph")

    st.pyplot(
        draw_graph(graph)
    )

    with st.expander("View Graph Details"):

        st.write("Vertices:")
        st.write(list(graph.nodes()))

        st.write("Edges:")
        st.write(list(graph.edges()))

        st.write("Vertex Degrees:")
        st.json(dict(graph.degree()))

    # --------------------------------
    # ALGORITHM SELECTION
    # --------------------------------

    st.header("Choose Algorithm")

    algorithm = st.selectbox(
        "Algorithm",
        [
            "Backtracking",
            "Genetic Algorithm",
            "Memetic Algorithm"
        ]
    )

    population_size = 50
    generations = 200
    mutation_rate = 0.05
    local_search_steps = 10
    selection_method = "tournament"
    crossover_method = "uniform"
    mutation_method = "random"

    # --------------------------------
    # ALGORITHM PARAMETERS
    # --------------------------------

    if algorithm in [
        "Genetic Algorithm",
        "Memetic Algorithm"
    ]:

        st.subheader("Algorithm Parameters")

        population_size = st.slider(
            "Population Size",
            min_value=10,
            max_value=200,
            value=50,
            step=10
        )

        generations = st.slider(
            "Number of Generations",
            min_value=10,
            max_value=1000,
            value=200,
            step=10
        )

        mutation_rate = st.slider(
            "Mutation Rate",
            min_value=0.01,
            max_value=0.5,
            value=0.05,
            step=0.01
        )

        selection_method = st.selectbox(
            "Selection Method", ["tournament", "roulette"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="main_selection_method"
        )
        crossover_method = st.selectbox(
            "Crossover Method", ["uniform", "one_point"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="main_crossover_method"
        )
        mutation_method = st.selectbox(
            "Mutation Method", ["random", "swap"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="main_mutation_method"
        )

        if algorithm == "Memetic Algorithm":

            local_search_steps = st.slider(
                "Local Search Steps",
                min_value=1,
                max_value=50,
                value=10
            )

    # --------------------------------
    # SOLVE GRAPH
    # --------------------------------

    if st.button(
        "Solve Graph",
        type="primary"
    ):

        try:

            with st.spinner(
                "Solving graph. Please wait..."
            ):

                if algorithm == "Backtracking":

                    result = solve_backtracking(graph)

                elif algorithm == "Genetic Algorithm":

                    result = solve_genetic(
                        graph,
                        population_size=population_size,
                        generations=generations,
                        mutation_rate=mutation_rate,
                        selection_method=selection_method,
                        crossover_method=crossover_method,
                        mutation_method=mutation_method
                    )

                else:

                    result = solve_memetic(
                        graph,
                        population_size=population_size,
                        generations=generations,
                        mutation_rate=mutation_rate,
                        local_search_steps=local_search_steps,
                        selection_method=selection_method,
                        crossover_method=crossover_method,
                        mutation_method=mutation_method
                    )

        except (ValueError, TypeError) as error:

            st.error(str(error))
            st.stop()

        coloring = result["coloring"]

        metrics = evaluate_coloring(
            graph,
            coloring,
            result.get("execution_time")
        )

        # --------------------------------
        # RESULTS
        # --------------------------------

        st.header("Results")

        if result["success"] and metrics["valid"]:

            if algorithm == "Backtracking":
                st.success(
                    "A valid coloring was found. Backtracking confirms "
                    "that the number of colors is optimal."
                )
            else:
                st.success(
                    "A valid coloring was found. However, GA/MA do not "
                    "prove that it uses the minimum possible number of colors."
                )

        elif metrics["valid"]:

            st.warning(
                "The algorithm did not discover a solution. "
                "A valid fallback coloring was returned."
            )

        else:

            st.error(
                "No valid coloring was found."
            )

        # --------------------------------
        # METRICS
        # --------------------------------

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Colors Used",
            metrics["number_of_colors"]
        )

        col2.metric(
            "Conflicts",
            metrics["conflicts"]
        )

        col3.metric(
            "Execution Time",
            f"{metrics['execution_time']:.6f} s"
        )

        if algorithm == "Backtracking" and result.get("success"):
            st.info(
                f"Optimality: proven by Backtracking. Chromatic number = "
                f"{metrics['number_of_colors']}."
            )
        elif algorithm in ["Genetic Algorithm", "Memetic Algorithm"] and result.get("success"):
            st.info(
                f"Solution status: valid, but optimality is not proven. "
                f"The algorithm used {metrics['number_of_colors']} colors. "
                "Compare with Backtracking to check whether it reaches the "
                "known optimum for this graph."
            )

        if "attempts" in result:

            st.write(
                "Number of Attempts:",
                result["attempts"]
            )

        if "k_tested" in result:

            st.write(
                "Number of Colors Tested:",
                result["k_tested"]
            )

        if "backtracks" in result:

            st.write(
                "Backtracking Operations:",
                result["backtracks"]
            )

        # --------------------------------
        # COLORED GRAPH
        # --------------------------------

        st.subheader("Colored Graph")

        st.pyplot(
            draw_graph(
                graph,
                coloring
            )
        )

        # --------------------------------
        # VERTEX COLOR TABLE
        # --------------------------------

        st.subheader("Vertex Colors")

        color_table = [
            {
                "Vertex": vertex,
                "Color": color
            }
            for vertex, color in coloring.items()
        ]

        st.dataframe(
            color_table,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------
        # ALGORITHM DETAILS
        # --------------------------------

        with st.expander("Algorithm Details"):

            st.json(result)

        # --------------------------------
        # GENERATION PROGRESS (GA / MA)
        # --------------------------------

        generation_history = result.get("generation_history", [])

        if generation_history:
            if algorithm == "Genetic Algorithm":
                progress_title = "Genetic Algorithm"
            elif algorithm == "Memetic Algorithm":
                progress_title = "Memetic Algorithm"
            else:
                progress_title = None

            if progress_title:
                st.subheader(f"{progress_title} Generation Progress")
                st.caption(
                    "Fitness is the number of conflicting edges. "
                    "A value of zero means a valid coloring was found."
                )
                progress_figure = plot_generation_progress(
                    generation_history,
                    progress_title
                )
                if progress_figure is not None:
                    st.pyplot(progress_figure)
                    plt.close(progress_figure)


# ================================================
# PAGE 2: EXPERIMENTS & COMPARISON
# ================================================

else:

    st.header("Experiments & Comparison")

    st.write(
        "Compare Backtracking, Genetic Algorithm, "
        "and Memetic Algorithm using the same test graphs."
    )

    st.info(
        "Running experiments may take some time. "
        "Results are saved in CSV files."
    )

    # --------------------------------
    # RUN EXPERIMENTS
    # --------------------------------

    if st.button(
        "Run Experiments",
        type="primary"
    ):

        try:

            with st.spinner(
                "Running experiments. Please wait..."
            ):

                results_df, summary_df = run_experiments()

            st.success(
                "Experiments completed successfully!"
            )

            # Old custom chart result is no longer
            # associated with the newly generated experiments.
            st.session_state.pop(
                "custom_tuning_chart_result",
                None
            )

            st.session_state.pop(
                "custom_experiment_output",
                None
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Experiment error: {error}"
            )

    # --------------------------------
    # LOAD RESULTS
    # --------------------------------

    if not os.path.exists(SUMMARY_FILE):

        st.warning(
            "No experiment results are available yet. "
            "Click Run Experiments to generate them."
        )

    else:

        summary_df = pd.read_csv(
            SUMMARY_FILE
        )

        st.subheader("Algorithm Comparison")

        graph_names = sorted(
            summary_df["graph"].unique()
        )

        selected_graph = st.selectbox(
            "Select Test Graph",
            graph_names
        )

        # --------------------------------
        # BASELINE COMPARISON
        # --------------------------------

        baseline_df = summary_df[
            (summary_df["graph"] == selected_graph)
            &
            (
                (
                    (summary_df["algorithm"] == "Backtracking")
                    &
                    (summary_df["configuration"] == "Exact")
                )
                |
                (
                    (summary_df["algorithm"] == "Genetic")
                    &
                    (summary_df["configuration"] == "GA_Baseline")
                )
                |
                (
                    (summary_df["algorithm"] == "Memetic")
                    &
                    (summary_df["configuration"] == "MA_Baseline")
                )
            )
        ].copy()

        display_columns = [
            "algorithm",
            "average_colors",
            "average_time",
            "average_conflicts",
            "success_rate",
            "valid_rate",
            "optimal_rate"
        ]

        st.dataframe(
            baseline_df[display_columns].rename(
                columns={
                    "algorithm": "Algorithm",
                    "average_colors": "Average Colors",
                    "average_time": "Average Time (s)",
                    "average_conflicts": "Average Conflicts",
                    "success_rate": "Success Rate (%)",
                    "valid_rate": "Valid Rate (%)",
                    "optimal_rate": "Optimal Rate (%)"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------
        # EXECUTION TIME COMPARISON
        # --------------------------------

        st.subheader(
            "Execution Time Comparison"
        )

        time_chart = plot_algorithm_comparison(
            summary_df,
            selected_graph,
            "average_time"
        )

        if time_chart is not None:

            st.pyplot(time_chart)
            plt.close(time_chart)

        # --------------------------------
        # NUMBER OF COLORS COMPARISON
        # --------------------------------

        st.subheader(
            "Number of Colors Comparison"
        )

        colors_chart = plot_algorithm_comparison(
            summary_df,
            selected_graph,
            "average_colors"
        )

        if colors_chart is not None:

            st.pyplot(colors_chart)
            plt.close(colors_chart)

        # --------------------------------
        # CONFLICTS COMPARISON
        # --------------------------------

        st.subheader(
            "Average Conflicts Comparison"
        )

        conflicts_chart = plot_algorithm_comparison(
            summary_df,
            selected_graph,
            "average_conflicts"
        )

        if conflicts_chart is not None:

            st.pyplot(conflicts_chart)
            plt.close(conflicts_chart)

        # =================================
        # PARAMETER TUNING
        # =================================

        st.divider()

        st.header("Parameter Tuning")

        st.write(
            "Experiment with different algorithm parameters "
            "and evaluate their effect on performance."
        )

        tuning_algorithm = st.selectbox(
            "Choose Algorithm for Parameter Tuning",
            [
                "Genetic",
                "Memetic"
            ]
        )

        # --------------------------------
        # CUSTOM PARAMETERS
        # --------------------------------

        st.subheader("Customize Parameters")

        custom_population = st.slider(
            "Population Size",
            min_value=10,
            max_value=200,
            value=50,
            step=10,
            key="tuning_population"
        )

        custom_generations = st.slider(
            "Number of Generations",
            min_value=10,
            max_value=1000,
            value=200,
            step=10,
            key="tuning_generations"
        )

        custom_mutation = st.slider(
            "Mutation Rate",
            min_value=0.01,
            max_value=0.5,
            value=0.05,
            step=0.01,
            key="tuning_mutation"
        )

        custom_selection = st.selectbox(
            "Selection Method", ["tournament", "roulette"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="tuning_selection"
        )
        custom_crossover = st.selectbox(
            "Crossover Method", ["uniform", "one_point"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="tuning_crossover"
        )
        custom_mutation_method = st.selectbox(
            "Mutation Method", ["random", "swap"],
            format_func=lambda value: value.replace("_", " ").title(),
            key="tuning_mutation_method"
        )

        custom_local_search = 10

        if tuning_algorithm == "Memetic":

            custom_local_search = st.slider(
                "Local Search Steps",
                min_value=1,
                max_value=50,
                value=10,
                key="tuning_local_search"
            )

        # --------------------------------
        # METRIC SELECTION
        # --------------------------------

        tuning_metric = st.selectbox(
            "Choose Metric",
            [
                "average_time",
                "average_colors",
                "average_conflicts",
                "optimal_rate"
            ],
            format_func=lambda metric: metric.replace(
                "_", " "
            ).title()
        )

        # --------------------------------
        # PRESET CONFIGURATIONS
        # --------------------------------

        st.subheader(
            "Preset Configurations Comparison"
        )

        if tuning_algorithm == "Genetic":

            tuning_configurations = [
                "GA_Baseline",
                "GA_Population_60",
                "GA_Mutation_10",
                "GA_Generations_200"
            ]

        else:

            tuning_configurations = [
                "MA_Baseline",
                "MA_Population_60",
                "MA_Mutation_10",
                "MA_Local_Search_10"
            ]

        # Get preset results for the selected
        # algorithm and graph.

        tuning_df = summary_df[
            (summary_df["graph"] == selected_graph)
            &
            (summary_df["algorithm"] == tuning_algorithm)
            &
            (
                summary_df["configuration"].isin(
                    tuning_configurations
                )
            )
        ].copy()

        tuning_df = (
            tuning_df.set_index("configuration")
            .reindex(tuning_configurations)
            .dropna(subset=[tuning_metric])
            .reset_index()
        )

        # --------------------------------
        # CUSTOM RESULT FOR CHART ONLY
        # --------------------------------

        custom_chart_result = st.session_state.get(
            "custom_tuning_chart_result"
        )

        chart_labels = tuning_df[
            "configuration"
        ].tolist()

        chart_values = tuning_df[
            tuning_metric
        ].tolist()

        # Add custom result only if it belongs
        # to the currently selected graph and algorithm.

        if (
            custom_chart_result is not None
            and custom_chart_result["graph"] == selected_graph
            and custom_chart_result["algorithm"] == tuning_algorithm
        ):

            custom_value = custom_chart_result.get(
                tuning_metric
            )

            if (
                custom_value is not None
                and pd.notna(custom_value)
            ):

                chart_labels.append(
                    custom_chart_result["label"]
                )

                chart_values.append(
                    custom_value
                )

        # --------------------------------
        # DRAW PARAMETER TUNING CHART
        # --------------------------------

        if chart_values:

            tuning_figure, tuning_axis = plt.subplots(
                figsize=(10, 4)
            )

            tuning_axis.bar(
                chart_labels,
                chart_values
            )

            tuning_axis.set_title(
                f"{tuning_algorithm} Parameter Tuning - {selected_graph}"
            )

            tuning_axis.set_ylabel(
                tuning_metric.replace("_", " ").title()
            )

            tuning_axis.set_xlabel(
                "Configuration"
            )

            tuning_axis.tick_params(
                axis="x",
                rotation=20
            )

            tuning_figure.tight_layout()

            st.pyplot(tuning_figure)

            plt.close(tuning_figure)

        else:

            st.warning(
                "No results are available for this selection."
            )

        # --------------------------------
        # PRESET + CUSTOM CONFIGURATIONS TABLE
        # --------------------------------

        tuning_columns = [
            "configuration",
            "average_colors",
            "average_time",
            "average_conflicts",
            "success_rate",
            "valid_rate",
            "optimal_rate"
        ]

        # Start with preset configurations.
        display_tuning_df = tuning_df.copy()

        # Get custom experiment results.
        custom_output = st.session_state.get(
            "custom_experiment_output"
        )

        custom_chart_result = st.session_state.get(
            "custom_tuning_chart_result"
        )

        # Add custom row only when it matches
        # the currently selected graph and algorithm.

        if (
            custom_output is not None
            and custom_chart_result is not None
            and custom_chart_result["graph"] == selected_graph
            and custom_chart_result["algorithm"] == tuning_algorithm
            and custom_output["parameters"]["Algorithm"] == tuning_algorithm
        ):

            custom_row = pd.DataFrame([{

                "configuration": custom_chart_result["label"],

                "average_colors": custom_output["average_colors"],

                "average_time": custom_output["average_time"],

                "average_conflicts": custom_output["average_conflicts"],

                "success_rate": custom_output["valid_rate"],

                "valid_rate": custom_output["valid_rate"],

                "optimal_rate": custom_output["optimal_rate"]

            }])

            display_tuning_df = pd.concat(
                [
                    display_tuning_df,
                    custom_row
                ],
                ignore_index=True
            )

        # Display preset and custom results.

        st.dataframe(
            display_tuning_df[tuning_columns].rename(
                columns={
                    "configuration": "Configuration",
                    "average_colors": "Average Colors",
                    "average_time": "Average Time (s)",
                    "average_conflicts": "Average Conflicts",
                    "success_rate": "Success Rate (%)",
                    "valid_rate": "Valid Rate (%)",
                    "optimal_rate": "Optimal Rate (%)"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

        # =================================
        # CUSTOM PARAMETER EXPERIMENT
        # =================================

        st.divider()

        st.subheader(
            "Run Custom Parameter Experiment"
        )

        st.write(
            "Run the selected algorithm using your own parameters "
            "on the selected test graph."
        )

        # --------------------------------
        # RUN CUSTOM TUNING
        # --------------------------------

        if st.button(
            "Run Custom Tuning",
            type="primary"
        ):

            graphs = create_test_graphs()

            tuning_graph = graphs[selected_graph]

            try:

                with st.spinner(
                    "Running custom parameter experiments..."
                ):

                    # Find the exact reference solution.

                    bt_result = solve_backtracking(
                        tuning_graph
                    )

                    if not bt_result["success"]:

                        raise RuntimeError(
                            "Could not find the reference solution."
                        )

                    optimal_colors = bt_result["colors_used"]

                    custom_results = []

                    # Run three trials.

                    for trial in range(1, 4):

                        if tuning_algorithm == "Genetic":

                            result = solve_genetic(
                                tuning_graph,
                                population_size=custom_population,
                                generations=custom_generations,
                                mutation_rate=custom_mutation,
                                seed=5000 + trial,
                                selection_method=custom_selection,
                                crossover_method=custom_crossover,
                                mutation_method=custom_mutation_method
                            )

                        else:

                            result = solve_memetic(
                                tuning_graph,
                                population_size=custom_population,
                                generations=custom_generations,
                                mutation_rate=custom_mutation,
                                local_search_steps=custom_local_search,
                                seed=6000 + trial,
                                selection_method=custom_selection,
                                crossover_method=custom_crossover,
                                mutation_method=custom_mutation_method
                            )

                        coloring = result["coloring"]

                        evaluation = evaluate_coloring(
                            tuning_graph,
                            coloring,
                            result["execution_time"]
                        )

                        valid_solution = (
                            result["success"]
                            and evaluation["valid"]
                        )

                        custom_results.append({

                            "Trial": trial,

                            "Valid": valid_solution,

                            "Colors Used": (
                                evaluation["number_of_colors"]
                                if valid_solution
                                else None
                            ),

                            "Conflicts": (
                                evaluation["conflicts"]
                                if valid_solution
                                else None
                            ),

                            "Execution Time": result["execution_time"],

                            "Optimal": (
                                valid_solution
                                and evaluation["number_of_colors"]
                                == optimal_colors
                            )

                        })

                # --------------------------------
                # CALCULATE CUSTOM METRICS
                # --------------------------------

                custom_df = pd.DataFrame(
                    custom_results
                )

                successful_results = custom_df[
                    custom_df["Valid"]
                ]

                average_time = custom_df[
                    "Execution Time"
                ].mean()

                average_colors = successful_results[
                    "Colors Used"
                ].mean()

                average_conflicts = custom_df[
                    "Conflicts"
                ].mean()

                optimal_rate = (
                    custom_df["Optimal"].sum()
                    / len(custom_df)
                ) * 100

                valid_rate = (
                    custom_df["Valid"].sum()
                    / len(custom_df)
                ) * 100

                # --------------------------------
                # SAVE CUSTOM RESULT FOR CHART
                # --------------------------------

                custom_label = (
                    f"Custom (P={custom_population}, "
                    f"G={custom_generations}, "
                    f"M={custom_mutation}, S={custom_selection}, "
                    f"C={custom_crossover}, Mut={custom_mutation_method})"
                )

                st.session_state[
                    "custom_tuning_chart_result"
                ] = {

                    "graph": selected_graph,

                    "algorithm": tuning_algorithm,

                    "label": custom_label,

                    "average_time": average_time,

                    "average_colors": average_colors,

                    "average_conflicts": average_conflicts,

                    "optimal_rate": optimal_rate

                }

                # --------------------------------
                # SAVE CUSTOM EXPERIMENT OUTPUT
                # --------------------------------

                st.session_state[
                    "custom_experiment_output"
                ] = {

                    "custom_df": custom_df,

                    "average_time": average_time,

                    "average_colors": average_colors,

                    "average_conflicts": average_conflicts,

                    "valid_rate": valid_rate,

                    "optimal_rate": optimal_rate,

                    "optimal_colors": optimal_colors,

                    "parameters": {

                        "Algorithm": tuning_algorithm,

                        "Population Size": custom_population,

                        "Generations": custom_generations,

                        "Mutation Rate": custom_mutation,

                        "Selection Method": custom_selection,

                        "Crossover Method": custom_crossover,

                        "Mutation Method": custom_mutation_method,

                        "Local Search Steps": (
                            custom_local_search
                            if tuning_algorithm == "Memetic"
                            else "Not applicable"
                        ),

                        "Number of Trials": 3

                    }

                }

                # Rerun to update the chart using
                # the newly saved custom result.

                st.rerun()

            except (ValueError, TypeError, RuntimeError) as error:

                st.error(
                    f"Custom experiment error: {error}"
                )

        # =================================
        # DISPLAY CUSTOM EXPERIMENT RESULTS
        # =================================

        custom_output = st.session_state.get(
            "custom_experiment_output"
        )

        if custom_output is not None:

            st.success(
                "Custom experiments completed!"
            )

            st.subheader(
                "Custom Experiment Results"
            )

            st.dataframe(
                custom_output["custom_df"],
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------
            # CUSTOM METRICS
            # --------------------------------

            st.subheader(
                "Custom Experiment Metrics"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Average Time",
                f'{custom_output["average_time"]:.6f} s'
            )

            col2.metric(
                "Average Colors",
                (
                    round(custom_output["average_colors"], 2)
                    if pd.notna(custom_output["average_colors"])
                    else "N/A"
                )
            )

            col3.metric(
                "Average Conflicts",
                (
                    round(custom_output["average_conflicts"], 2)
                    if pd.notna(custom_output["average_conflicts"])
                    else "N/A"
                )
            )

            col4, col5 = st.columns(2)

            col4.metric(
                "Valid Rate",
                f'{custom_output["valid_rate"]:.2f}%'
            )

            col5.metric(
                "Optimal Rate",
                f'{custom_output["optimal_rate"]:.2f}%'
            )

            st.caption(
                "Reference Chromatic Number: "
                f'{custom_output["optimal_colors"]}'
            )

            # --------------------------------
            # USED PARAMETERS
            # --------------------------------

            st.write(
                "Parameters Used:"
            )

            st.json(
                custom_output["parameters"]
            )

        # =================================
        # DETAILED RESULTS
        # =================================

        st.divider()

        st.subheader(
            "Detailed Experiment Results"
        )

        if os.path.exists(DETAILS_FILE):

            details_df = pd.read_csv(
                DETAILS_FILE
            )

            selected_details = details_df[
                details_df["graph"] == selected_graph
            ]

            st.dataframe(
                selected_details,
                use_container_width=True,
                hide_index=True
            )

            csv_data = details_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Detailed Results CSV",
                data=csv_data,
                file_name="detailed_results.csv",
                mime="text/csv"
            )

        summary_csv = summary_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Comparison Summary CSV",
            data=summary_csv,
            file_name="comparison_summary.csv",
            mime="text/csv"
        )