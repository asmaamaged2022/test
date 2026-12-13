import time

from core.graph_utils import (
    count_conflicts,
    is_valid_coloring,
    get_number_of_colors
)

def evaluate_coloring(graph, coloring, execution_time=None):

    conflicts = count_conflicts(graph, coloring)

    valid = is_valid_coloring(graph, coloring)

    number_of_colors = get_number_of_colors(coloring)

    return {
        "valid": valid,
        "conflicts": conflicts,
        "number_of_colors": number_of_colors,
        "execution_time": execution_time
    }


def measure_execution_time(function, *args, **kwargs):

    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    execution_time = time.perf_counter() - start_time

    return result, execution_time