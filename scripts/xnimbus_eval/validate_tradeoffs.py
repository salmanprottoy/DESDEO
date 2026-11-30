"""Check the XNIMBUS trade-off convention against the solver.

The panel reports ``tradeoff[i][j] = -lambda_j / lambda_i`` from the scaled multipliers. The chat reads it as
"improving objective i by one unit changes objective j by about ``value`` units". This script tests that
reading numerically: for each solution of the benchmark iteration and each pair (i, j) of active objectives,
it solves an epsilon-constraint problem that forces f_i to improve by ``delta``, keeps every other objective at
least as good as in the solution, and optimises f_j. The observed rate ``(f_j_new - f_j) / delta`` is the local
Pareto trade-off. It is compared with the panel value and with its reciprocal.

    uv run python scripts/xnimbus_eval/validate_tradeoffs.py [--delta 1e-3] [--json out.json]
"""

import argparse
import json
from pathlib import Path

from desdeo.api.routers.xnimbus import (
    SCALARIZATION_ORDER,
    compute_effective_multipliers,
    compute_tradeoffs,
    filter_lagrange_multipliers,
)
from desdeo.mcdm.nimbus import generate_starting_point, solve_sub_problems
from desdeo.problem.testproblems import river_pollution_problem
from desdeo.tools.pyomo_solver_interfaces import PyomoIpoptSolver
from desdeo.tools.scalarization import add_epsilon_constraints
from desdeo.tools.utils import flip_maximized_objective_values, get_corrected_ideal, get_corrected_nadir


def observed_rate(problem, solution: dict[str, float], i: str, j: str, delta: float) -> tuple[float, bool]:
    """Change of f_j per unit improvement of f_i along the Pareto front, holding the others."""
    sign = {obj.symbol: (-1.0 if obj.maximize else 1.0) for obj in problem.objectives}
    # epsilon constraints are in minimisation form: g = sign * f <= eps
    epsilons = {}
    for obj in problem.objectives:
        k = obj.symbol
        if k == j:
            continue
        target = solution[k] + (delta if obj.maximize else -delta) if k == i else solution[k]
        epsilons[k] = sign[k] * target
    others = {obj.symbol: f"{obj.symbol}_eps" for obj in problem.objectives if obj.symbol != j}
    scalarized, target, _ = add_epsilon_constraints(problem, "eps_target", others, j, epsilons)
    result = PyomoIpoptSolver(scalarized).solve(target)
    new = result.optimal_objectives
    improvement_i = (new[i] - solution[i]) if problem.get_objective(i).maximize else (solution[i] - new[i])
    rate = (new[j] - solution[j]) / improvement_i if improvement_i else float("nan")
    return rate, bool(result.success)


def main() -> None:
    """Re-solve the benchmark iteration and print panel vs observed trade-offs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=float, default=1e-3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    problem = river_pollution_problem(five_objective_variant=False)
    current = generate_starting_point(problem, solver=PyomoIpoptSolver).optimal_objectives
    reference_point = dict(current)
    reference_point["f_1"] = current["f_1"] + 0.1
    reference_point["f_3"] = current["f_3"] - 1.0
    results = solve_sub_problems(problem, current, reference_point, 2, solver=PyomoIpoptSolver)
    symbols = [obj.symbol for obj in problem.objectives]

    rows = []
    for index, result in enumerate(results):
        scalarization = SCALARIZATION_ORDER[index]
        effective = compute_effective_multipliers(
            selected_multipliers=filter_lagrange_multipliers(result.lagrange_multipliers, symbols),
            scalarization=scalarization,
            ideal=get_corrected_ideal(problem),
            nadir=get_corrected_nadir(problem),
            reference_point=flip_maximized_objective_values(problem, reference_point),
        )
        tradeoffs = compute_tradeoffs(effective)
        active = [s for s in symbols if abs(effective.get(s, 0.0)) > 0]
        solution = {s: float(result.optimal_objectives[s]) for s in symbols}
        print(f"\nSolution {index + 1} ({scalarization}); effective multipliers: "
              + ", ".join(f"{s}={effective[s]:.4g}" for s in symbols))
        for i in active:
            for j in active:
                if i == j:
                    continue
                panel = tradeoffs[i][j]
                rate, ok = observed_rate(problem, solution, i, j, args.delta)
                reciprocal = 1 / panel if panel else float("nan")
                rows.append({"solution": index + 1, "scalarization": scalarization, "i": i, "j": j,
                             "panel": panel, "panel_reciprocal": reciprocal, "observed": rate, "solver_ok": ok})
                print(f"  improve {i} by 1 -> {j} changes by: observed {rate:+.4g} | "
                      f"panel {panel:+.4g} | 1/panel {reciprocal:+.4g} | solver ok {ok}")
    if args.json:
        args.json.write_text(json.dumps({"delta": args.delta, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
