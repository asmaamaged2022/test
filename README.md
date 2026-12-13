# Graph Colouring Problem Solver

AI310 / CS361 Artificial Intelligence, Fall 2026. Project idea 16.

Colours the vertices of an undirected graph so that no two adjacent vertices share a colour, using as few colours as possible. Three algorithms are implemented and compared: **Backtracking**, a **Genetic Algorithm (GA)** and a **Memetic Algorithm (MA)**.

## Features

- Manual graph input (vertices and edges) or ready-made sample graphs.
- Drawing of the original and the coloured graph, with a vertex-colour table.
- Number of colours, conflicts and execution time for every run.
- Adjustable population size, generations, mutation rate, selection, crossover, mutation and local search steps.
- Generation progress plot for GA and MA.
- Comparison experiments, custom parameter tuning and CSV download.

## Requirements and installation

Python 3 with NetworkX, Streamlit, Matplotlib, NumPy and Pandas.

```bash
pip install -r requirements.txt
```

## Running

Run all commands from the project folder (the one containing `app.py`).

| Command | What it does | Output in `results/` |
|---|---|---|
| `streamlit run app.py` | Opens the application | None |
| `python -m experiments.compare_algorithms` | Compares the three algorithms on 14 graphs | `detailed_results.csv`, `comparison_summary.csv` |
| `python -m experiments.convergence` | Records GA/MA progress on 4 graphs | `generation_history.csv`, `convergence_*.png` |
| `python -m experiments.operator_study` | Studies operators, population, local search and survivor selection | `operator_study.csv`, `generations_GA.png`, `generations_MA.png` |

The experiment commands overwrite the files listed. Execution times change from one machine and run to another.

## Using the application

**Graph Solver** page:

1. Choose *Manual Input* or *Sample Graph* in the sidebar.
2. For manual input, write vertices separated by commas and one edge per line:

   ```text
   Vertices: A, B, C, D
   Edges:
   A,B
   A,C
   B,C
   C,D
   ```

3. Choose an algorithm, set its parameters and press **Solve Graph**.

**Experiments & Comparison** page: run the experiment suite, compare algorithms on a selected graph, tune GA/MA parameters and download the result tables.

## Algorithms

All three start with `k` equal to the size of a greedily found clique (a valid lower bound) and increase `k` until a colouring is found.

**Backtracking.** Exhaustive recursive search for each `k`. The next vertex is the one with the most distinct neighbour colours (DSATUR), ties broken by degree. The first successful `k` is the optimal number of colours. Worst-case time is exponential and there is no time limit.

**Genetic Algorithm.**

- Chromosome: one integer (colour) per vertex.
- Fitness: number of conflicting edges (0 means a valid colouring).
- Selection: tournament (default) or roulette wheel.
- Crossover: uniform (default) or one-point.
- Mutation: random reset (default) or swap.
- Survivors: the new generation replaces the old one, keeping the best chromosome (elitism).

**Memetic Algorithm.** The GA plus local search on every child: a conflicted vertex is given a colour with the fewest conflicts.

GA and MA are random methods and do not prove that a solution is optimal. If they fail for every `k`, one colour per vertex is returned and marked as a fallback.

## Default parameters

| Parameter | Application | Comparison baseline |
|---|---|---|
| Population size | 50 | 30 |
| Generations | 200 | 100 |
| Mutation rate | 0.05 | 0.05 |
| Local search steps (MA) | 10 | 5 |

## Experiments

**Comparison:** 14 graphs with 6 to 15 vertices (path, cycles, complete, bipartite, wheel, Petersen, prism, grid, chorded cycle and seeded random graphs). Backtracking runs once per graph. Each of the 4 GA and 4 MA configurations runs 3 seeded trials.

With the baseline settings, MA reached the optimal number of colours in all 42 runs and GA in 40 of 42. Backtracking was the fastest on these small graphs.

**Operator study:** two harder random graphs (50 and 70 vertices) with fixed `k`, 10 trials per setting. One setting changes at a time. Main observations on these graphs:

- MA ended with far fewer conflicts than GA.
- Tournament selection beat roulette wheel, and random reset beat swap.
- A mutation rate of 0.01 gave the best results, and 0.2 the worst.
- Removing elitism made results worse; keeping the best of parents and children (μ+λ) worked best on the 70-vertex graph.

The alternative survivor selection methods exist only in the study script, not in the application.

## Project structure

```text
├── app.py                     Streamlit interface
├── algorithms/
│   ├── backtracking.py
│   ├── genetic.py
│   └── memetic.py
├── core/
│   ├── graph_utils.py         Graph creation, validation and conflicts
│   └── metrics.py             Solution evaluation
├── experiments/
│   ├── compare_algorithms.py
│   ├── convergence.py
│   └── operator_study.py
├── visualization/
│   ├── charts.py
│   └── graph_draw.py
├── data/sample_graphs.json
├── results/                   CSV files and plots
├── Graph_Colouring_Documentation.docx / .pdf
└── requirements.txt
```

## Limitations

- Backtracking can take very long on large graphs.
- The comparison graphs are small and use only 3 trials per configuration.
- The "average conflicts" comparison counts successful runs only, so it shows 0.

## Team

| Name | ID | Role (all members: report) |
|---|---|---|
| أحمد محمد سيد محمد | 212400087 | GA and MA |
| أسماء ماجد السيد خليل | 212400148 | GA and MA |
| عبدالرحمن أبوالفضل قاسم محمد | 212400558 | Backtracking |
| عمر شريف عبدالله أحمد | 212401186 | Experiments and comparison |
| حبيبة الله أحمد حامد | 212401754 | Experiments and comparison |
| محمد أيمن الدمرداش عبد الرازق | 212401839 | Backtracking |

## Applications

Exam timetabling, register allocation in compilers, wireless frequency assignment, map colouring and resource allocation.
