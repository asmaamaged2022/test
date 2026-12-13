import random
import time

from core.graph_utils import validate_graph

from algorithms.genetic import (
    create_population,
    select_parent,
    apply_crossover,
    apply_mutation,
    _prepare_graph_data,
    _count_conflicts_fast,
    _greedy_clique_lower_bound
)

def _local_search_fast(
    chromosome,
    neighbors,
    edges,
    k,
    steps
):
    chromosome = chromosome.copy()

    for _ in range(steps):

        # Find vertices involved in conflicts 
        conflicted_vertices = []

        for u, v in edges:
            if chromosome[u] == chromosome[v]:
                conflicted_vertices.append(u)
                conflicted_vertices.append(v)

        if not conflicted_vertices:
            break

        # Remove duplicates
        conflicted_vertices = list(
            dict.fromkeys(conflicted_vertices)
        )

        vertex = random.choice(conflicted_vertices)
        current_color = chromosome[vertex]
        vertex_neighbors = neighbors[vertex]

        # Calculate conflicts for every possible color
        color_conflicts = [0] * k

        for neighbor in vertex_neighbors:
            color_conflicts[chromosome[neighbor]] += 1

        best_conflicts = min(color_conflicts)

        # Choose a color minimizing local conflicts
        if best_conflicts <= color_conflicts[current_color]:

            best_colors = [
                color
                for color in range(k)
                if color_conflicts[color] == best_conflicts
            ]

            chromosome[vertex] = random.choice(best_colors)

    return chromosome


def solve_memetic(
    graph,
    population_size=50,
    generations=200,
    mutation_rate=0.05,
    local_search_steps=10,
    seed=None,
    selection_method="tournament",
    crossover_method="uniform",
    mutation_method="random"
):
    if seed is not None:
        random.seed(seed)

    if local_search_steps < 0:
        raise ValueError(
            "Local search steps cannot be negative."
        )

    if population_size < 2:
        raise ValueError(
            "Population size must be at least 2."
        )

    if generations < 0:
        raise ValueError(
            "Generations cannot be negative."
        )

    if not 0 <= mutation_rate <= 1:
        raise ValueError(
            "Mutation rate must be between 0 and 1."
        )

    start_time = time.perf_counter()

    validate_graph(graph)

    vertices, edges, neighbors = _prepare_graph_data(graph)

    number_of_vertices = len(vertices)

    attempts = 0
    generation_history = []

    lower_bound = _greedy_clique_lower_bound(graph)

    for k in range(
        lower_bound,
        number_of_vertices + 1
    ):
        population = create_population(
            population_size,
            number_of_vertices,
            k
        )

        best_chromosome = None
        best_fitness = float("inf")
        k_history = []

        for generation in range(generations + 1):

            # Optimized fitness evaluation
            fitnesses = [
                _count_conflicts_fast(chromosome, edges)
                for chromosome in population
            ]

            best_index = min(
                range(len(population)),
                key=fitnesses.__getitem__
            )

            current_best = population[best_index].copy()
            current_fitness = fitnesses[best_index]

            if current_fitness < best_fitness:
                best_fitness = current_fitness
                best_chromosome = current_best

            k_history.append({
                "generation": generation,
                "best_conflicts": int(best_fitness)
            })

            if best_fitness == 0:
                break

            if generation == generations:
                break

            # Elitism
            new_population = [
                best_chromosome.copy()
            ]

            while len(new_population) < population_size:

                parent1 = select_parent(population, fitnesses, selection_method)
                parent2 = select_parent(population, fitnesses, selection_method)
                child = apply_crossover(parent1, parent2, crossover_method)
                child = apply_mutation(child, k, mutation_rate, mutation_method)

                # Local improvement phase
                child = _local_search_fast(
                    child,
                    neighbors,
                    edges,
                    k,
                    local_search_steps
                )

                new_population.append(child)

            population = new_population

        attempts += 1
        generation_history.extend([
            {"k": k, **item} for item in k_history
        ])

        if best_fitness == 0:

            coloring = {
                vertex: best_chromosome[index]
                for index, vertex in enumerate(vertices)
            }

            return {
                "coloring": coloring,
                "success": True,
                "fallback_used": False,
                "solution_status": "valid_not_proven_optimal",
                "optimality_proven": False,
                "colors_used": len(set(coloring.values())),
                "k_tested": k,
                "attempts": attempts,
                "generation_history": generation_history,
                "execution_time": (
                    time.perf_counter() - start_time
                ) 
            }

    # Fallback coloring
    fallback_coloring = {
        vertex: index
        for index, vertex in enumerate(vertices)
    }

    return {
        "coloring": fallback_coloring,
        "success": False,
        "fallback_used": True,
        "solution_status": "valid_fallback_not_proven_optimal",
        "optimality_proven": False,
        "colors_used": number_of_vertices,
        "k_tested": number_of_vertices,
        "attempts": attempts,
        "generation_history": generation_history,
        "execution_time": (
            time.perf_counter() - start_time
        )
    }