import random
import time

from core.graph_utils import validate_graph

def _prepare_graph_data(graph):
    vertices = list(graph.nodes())

    vertex_index = {
        vertex: index
        for index, vertex in enumerate(vertices)
    }

    edges = [
        (
            vertex_index[u],
            vertex_index[v]
        )
        for u, v in graph.edges()
    ]

    neighbors = [
        []
        for _ in vertices
    ]

    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)

    neighbors = [
        tuple(items)
        for items in neighbors
    ]

    return vertices, edges, neighbors


def _count_conflicts_fast(chromosome, edges):
    conflicts = 0

    for u, v in edges:
        if chromosome[u] == chromosome[v]:
            conflicts += 1

    return conflicts  


def create_chromosome(number_of_vertices, k):
    return [
        random.randrange(k) 
        for _ in range(number_of_vertices)
    ]


def create_population(size, number_of_vertices, k):
    return [
        create_chromosome(number_of_vertices, k)
        for _ in range(size)
    ]


def tournament_selection(
    population,
    fitnesses,
    tournament_size=3
):
    candidates = random.sample(
        range(len(population)),
        min(tournament_size, len(population))
    )

    winner = min(
        candidates,
        key=lambda index: fitnesses[index]
    )

    return population[winner].copy()


def crossover(parent1, parent2):
    child = []

    for gene1, gene2 in zip(parent1, parent2):
        if random.random() < 0.5:
            child.append(gene1)
        else:
            child.append(gene2)

    return child


def mutate(chromosome, k, mutation_rate):  # random
    for index in range(len(chromosome)):
        if random.random() < mutation_rate:
            chromosome[index] = random.randrange(k)

    return chromosome

def select_parent(population, fitnesses, method="tournament"):
    if method == "tournament":
        return tournament_selection(population, fitnesses)
    if method == "roulette":
        weights = [1.0 / (1.0 + fitness) for fitness in fitnesses]               
        return random.choices(population, weights=weights, k=1)[0].copy()        
    raise ValueError("Selection method must be 'tournament' or 'roulette'.")


def apply_crossover(parent1, parent2, method="uniform"):
    if method == "uniform":
        return crossover(parent1, parent2)
    if method == "one_point":
        if len(parent1) < 2:
            return parent1.copy()
        point = random.randint(1, len(parent1) - 1)
        return parent1[:point] + parent2[point:]
    raise ValueError("Crossover method must be 'uniform' or 'one_point'.")


def apply_mutation(chromosome, k, mutation_rate, method="random"):
    """Mutate using random-reset or swap mutation."""
    if method == "random":
        return mutate(chromosome, k, mutation_rate)
    if method == "swap":
        for index in range(len(chromosome)):
            if random.random() < mutation_rate and len(chromosome) > 1:
                other = random.randrange(len(chromosome) - 1)
                if other >= index:
                    other += 1
                chromosome[index], chromosome[other] = chromosome[other], chromosome[index]
        return chromosome
    raise ValueError("Mutation method must be 'random' or 'swap'.")


def _run_ga_fast(
    edges,
    number_of_vertices,
    k,
    population_size,
    generations,
    mutation_rate,
    selection_method="tournament",
    crossover_method="uniform",
    mutation_method="random"
):
    population = create_population(
        population_size,
        number_of_vertices,
        k
    )

    best_chromosome = None
    best_fitness = float("inf")
    generation_history = []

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

        generation_history.append({
            "generation": generation,
            "best_conflicts": int(best_fitness)
        })

        # Stop when a valid coloring is found
        if best_fitness == 0:
            break

        if generation == generations:
            break

        # Elitism     2
        new_population = [
            best_chromosome.copy()
        ]

        while len(new_population) < population_size:

            parent1 = select_parent(population, fitnesses, selection_method)
            parent2 = select_parent(population, fitnesses, selection_method)
            child = apply_crossover(parent1, parent2, crossover_method)
            child = apply_mutation(child, k, mutation_rate, mutation_method)

            new_population.append(child)

        population = new_population

    return best_chromosome, best_fitness, generation_history

def _greedy_clique_lower_bound(graph):
    vertices = sorted(
        graph.nodes(),
        key=lambda vertex: graph.degree(vertex),
        reverse=True
    )

    clique = [] #{A , B , C}

    for vertex in vertices:
        if all(
            graph.has_edge(vertex, member)
            for member in clique
        ):
            clique.append(vertex)

    return max(1, len(clique))


def solve_genetic(
    graph,
    population_size=50,
    generations=200,
    mutation_rate=0.05,
    seed=None,
    selection_method="tournament",
    crossover_method="uniform",
    mutation_method="random"
):

    # keep in the same conditions
    if seed is not None:
        random.seed(seed)

    start_time = time.perf_counter()

    validate_graph(graph)

    vertices, edges, _ = _prepare_graph_data(graph)

    number_of_vertices = len(vertices)

    attempts = 0
    generation_history = []

    lower_bound = _greedy_clique_lower_bound(graph)

    for k in range(
        lower_bound,
        number_of_vertices + 1
    ):
        chromosome, conflicts, k_history = _run_ga_fast(
            edges,
            number_of_vertices,
            k,
            population_size,
            generations,
            mutation_rate,
            selection_method,
            crossover_method,
            mutation_method
        )

        attempts += 1
        generation_history.extend([
            {"k": k, **item} for item in k_history
        ])

        if conflicts == 0:
            coloring = {
                vertex: chromosome[index]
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

    # Fallback: assign a different color to every vertex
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