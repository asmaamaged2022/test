"""Effect of operators, population, local search and survivor selection.

One setting changes at a time against a common baseline. k is FIXED so that
only the setting under study affects the result.
Run from the project folder:  python -m experiments.operator_study
"""
import os
import random
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from algorithms.genetic import (
    create_population, select_parent, apply_crossover, apply_mutation,
    _prepare_graph_data, _count_conflicts_fast,
)
from algorithms.memetic import _local_search_fast

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TRIALS, GENERATIONS = 10, 100

# name: (vertices, edge probability, graph seed, fixed k)
GRAPHS = {"Random_50": (50, 0.3, 2, 9), "Random_70": (70, 0.5, 1, 13)}

BASE = dict(population=30, mutation_rate=0.05, selection="tournament",
            crossover="uniform", mutation="random", survivor="elite_1", ls_steps=5)

FACTORS = {
    "selection": ["tournament", "roulette"],
    "crossover": ["uniform", "one_point"],
    "mutation": ["random", "swap"],
    "mutation_rate": [0.01, 0.05, 0.10, 0.20],
    "population": [20, 30, 60],
    "survivor": ["no_elitism", "elite_1", "elite_5", "mu_plus_lambda"],
    "ls_steps": [1, 5, 10],
}


def run(job):
    graph_name, algorithm, factor, value, trial = job
    n, p, graph_seed, k = GRAPHS[graph_name]
    cfg = dict(BASE, **({factor: value} if factor else {}))
    _, edges, neighbors = _prepare_graph_data(nx.gnp_random_graph(n, p, seed=graph_seed))
    random.seed(3000 + trial)
    start = time.perf_counter()

    def fit(chromosome):
        return _count_conflicts_fast(chromosome, edges)

    population = create_population(cfg["population"], n, k)
    best = float("inf")
    history = []
    for generation in range(GENERATIONS + 1):
        fitnesses = [fit(c) for c in population]
        best = min(best, min(fitnesses))
        history.append(best)
        if best == 0 or generation == GENERATIONS:
            break
        elites = {"no_elitism": 0, "elite_5": 5}.get(cfg["survivor"], 1)
        if cfg["survivor"] == "mu_plus_lambda":
            elites = 0
        ranked = sorted(range(len(population)), key=fitnesses.__getitem__)
        children = [population[i].copy() for i in ranked[:elites]]
        while len(children) < cfg["population"]:
            child = apply_crossover(
                select_parent(population, fitnesses, cfg["selection"]),
                select_parent(population, fitnesses, cfg["selection"]),
                cfg["crossover"])
            child = apply_mutation(child, k, cfg["mutation_rate"], cfg["mutation"])
            if algorithm == "MA":
                child = _local_search_fast(child, neighbors, edges, k, cfg["ls_steps"])
            children.append(child)
        if cfg["survivor"] == "mu_plus_lambda":
            children = sorted(population + children, key=fit)[:cfg["population"]]
        population = children

    history += [best] * (GENERATIONS + 1 - len(history))
    return dict(graph=graph_name, algorithm=algorithm, factor=factor or "baseline",
                value=str(value), trial=trial, final_conflicts=best,
                success=best == 0, time=time.perf_counter() - start, history=history)


def main():
    jobs = []
    for graph in GRAPHS:
        for algorithm in ("GA", "MA"):
            for factor, values in FACTORS.items():
                if factor == "ls_steps" and algorithm == "GA":
                    continue
                jobs += [(graph, algorithm, factor, v, t)
                         for v in values for t in range(1, TRIALS + 1)]
    with Pool() as pool:
        rows = pool.map(run, jobs, chunksize=1)

    data = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    data.drop(columns="history").to_csv(os.path.join(RESULTS, "operator_study.csv"), index=False)

    # Separate generation plots for GA and MA (baseline, mean of all trials)
    for algorithm in ("GA", "MA"):
        figure, axis = plt.subplots(figsize=(9, 4))
        for graph in GRAPHS:
            part = data[(data.graph == graph) & (data.algorithm == algorithm)
                        & (data.factor == "selection") & (data.value == "tournament")]
            mean = pd.DataFrame(part.history.tolist()).mean()
            axis.plot(mean, label=f"{graph} (k = {GRAPHS[graph][3]})")
        axis.set_title(f"{algorithm}: mean best-so-far conflicts over {TRIALS} trials")
        axis.set_xlabel("Generation")
        axis.set_ylabel("Conflicts")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(RESULTS, f"generations_{algorithm}.png"), dpi=170)
        plt.close(figure)


if __name__ == "__main__":
    main()
