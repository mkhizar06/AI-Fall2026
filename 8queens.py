"""
Assignment 3: 8-Queens Problem using Hill Climbing Variants
-----------------------------------------------------------
Variants implemented:
  1. Steepest-Ascent Hill Climbing
  2. First-Choice Hill Climbing
  3. Random-Restart Hill Climbing

State representation:
  A list of 8 integers. state[col] = row of the queen in that column.
  Example: [0, 4, 7, 5, 2, 6, 1, 3]  (one queen per column, so no column clashes)

Heuristic h(state):
  Number of PAIRS of queens attacking each other (same row or same diagonal).
  Goal: h = 0
"""

import random
import time

N = 8  # board size / number of queens


""" Helpers for state representation, heuristic, and neighbors"""
def random_state():
    """Create a random board: one queen per column, random row for each."""
    return [random.randint(0, N - 1) for _ in range(N)]


def heuristic(state):
    """Count pairs of queens that attack each other (lower is better)."""
    attacks = 0
    for i in range(N):
        for j in range(i + 1, N):
            same_row = state[i] == state[j]
            same_diagonal = abs(state[i] - state[j]) == abs(i - j)
            if same_row or same_diagonal:
                attacks += 1
    return attacks


def get_neighbors(state):

    # All neighbors of a state: move ONE queen to a different row in its column.
    # Total = 8 columns x 7 other rows = 56 neighbors.
    
    neighbors = []
    for col in range(N):
        for row in range(N):
            if row != state[col]:
                neighbor = state[:]      # copy
                neighbor[col] = row
                neighbors.append(neighbor)
    return neighbors


def print_board(state):
    """Pretty-print the board (Q = queen, . = empty)."""
    for row in range(N):
        print(" ".join("Q" if state[col] == row else "." for col in range(N)))


# ----------------------------------------------------------------------
# Variant 1: Steepest-Ascent Hill Climbing
# ----------------------------------------------------------------------
def steepest_ascent(state):
    """
    At every step, look at ALL neighbors and move to the BEST one.
    Stops when no neighbor is strictly better (local minimum / plateau).

    Returns: (final_state, final_h, steps_taken)
    """
    current = state
    current_h = heuristic(current)
    steps = 0

    while current_h > 0:
        best_neighbor = None
        best_h = current_h

        for neighbor in get_neighbors(current):
            h = heuristic(neighbor)
            if h < best_h:
                best_h = h
                best_neighbor = neighbor

        if best_neighbor is None:   # stuck: no better neighbor exists
            break

        current, current_h = best_neighbor, best_h
        steps += 1

    return current, current_h, steps


# ----------------------------------------------------------------------
# Variant 2: First-Choice Hill Climbing
# ----------------------------------------------------------------------
def first_choice(state):
    """
    At every step, look at neighbors in RANDOM order and move to the FIRST
    one that is better than the current state. Does not evaluate all
    neighbors unless needed.
    Stops when none of the neighbors is better.

    Returns: (final_state, final_h, steps_taken)
    """
    current = state
    current_h = heuristic(current)
    steps = 0

    while current_h > 0:
        neighbors = get_neighbors(current)
        random.shuffle(neighbors)          # random order -> stochastic

        moved = False
        for neighbor in neighbors:
            h = heuristic(neighbor)
            if h < current_h:              # first improving neighbor
                current, current_h = neighbor, h
                steps += 1
                moved = True
                break

        if not moved:                      # stuck: tried all, none better
            break

    return current, current_h, steps


# ----------------------------------------------------------------------
# Variant 3: Random-Restart Hill Climbing
# ----------------------------------------------------------------------
def random_restart(max_restarts=1000):
    """
    Run steepest-ascent from a random start. If it gets stuck, throw the
    result away and start again from a NEW random board. Repeat until a
    solution is found.

    Returns: (final_state, final_h, total_steps, restarts_used)
    """
    total_steps = 0
    restarts = 0

    while restarts <= max_restarts:
        state, h, steps = steepest_ascent(random_state())
        total_steps += steps
        if h == 0:
            return state, h, total_steps, restarts
        restarts += 1

    return state, h, total_steps, restarts   # gave up (very unlikely)


# ----------------------------------------------------------------------
# Experiment: runs each variant many times and compare
# ----------------------------------------------------------------------
def run_experiment(name, solver, runs=100):
    """Run a variant `runs` times and collect statistics."""
    successes = 0
    total_steps = 0
    total_restarts = 0
    first_solution = None

    start = time.perf_counter()
    for _ in range(runs):
        if name == "Random-Restart":
            state, h, steps, restarts = solver()
            total_restarts += restarts
        else:
            state, h, steps = solver(random_state())

        total_steps += steps
        if h == 0:
            successes += 1
            if first_solution is None:
                first_solution = state
    elapsed = time.perf_counter() - start

    return {
        "name": name,
        "success_rate": 100.0 * successes / runs,
        "avg_steps": total_steps / runs,
        "avg_restarts": total_restarts / runs,
        "avg_time_ms": 1000.0 * elapsed / runs,
        "solution": first_solution,
    }


def main():
    random.seed(42)     
    RUNS = 100

    results = [
        run_experiment("Steepest-Ascent", steepest_ascent, RUNS),
        run_experiment("First-Choice", first_choice, RUNS),
        run_experiment("Random-Restart", random_restart, RUNS),
    ]

    print(f"\n8-Queens Hill Climbing  ({RUNS} runs per variant)\n")
    print(f"{'Variant':<18}{'Success Rate':>14}{'Avg Steps':>12}"
          f"{'Avg Restarts':>15}{'Avg Time (ms)':>16}")
    print("-" * 75)
    for r in results:
        restarts = f"{r['avg_restarts']:.2f}" if r["name"] == "Random-Restart" else "-"
        print(f"{r['name']:<18}{r['success_rate']:>13.1f}%{r['avg_steps']:>12.2f}"
              f"{restarts:>15}{r['avg_time_ms']:>16.3f}")

    # Show one example solution
    for r in results:
        if r["solution"]:
            print(f"\nExample solution found by {r['name']}: {r['solution']}")
            print_board(r["solution"])
            break


if __name__ == "__main__":
    main()
