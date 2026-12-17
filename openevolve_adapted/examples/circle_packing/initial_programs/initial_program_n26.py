# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


N_CIRCLES = 26
TARGET_VALUE = 2.636
PROBLEM_TYPE = "circle_packing_n26"


def run_packing():
    n = N_CIRCLES
    initial_centers = []
    initial_radii = []

    r_initial = 0.102
    buffer = 1e-6

    for row in range(5):
        x_start = r_initial + buffer

        if row in (0, 2, 4):
            num_circles = 5
        elif row == 1:
            num_circles = 6
        else:
            num_circles = 5

        if num_circles == 1:
            spacing_row = 0.0
        else:
            max_horizontal = 1 - 2 * r_initial
            spacing_row = max_horizontal / (num_circles - 1) if max_horizontal > 0 else 0.0

        for col in range(num_circles):
            x = x_start + col * spacing_row
            if row == 0:
                y = r_initial + buffer
            else:
                y = r_initial + buffer + row * np.sqrt(3) * r_initial

            if y + r_initial > 1 + 1e-6:
                y = 1 - r_initial - 1e-6

            initial_centers.append([x, y])
            initial_radii.append(r_initial + 0.003 if row == 2 else r_initial)

    variables_initial = []
    for i in range(n):
        variables_initial.extend(initial_centers[i])
        variables_initial.append(initial_radii[i])

    def objective(vars_):
        total = 0.0
        for i in range(n):
            idx = i * 3
            total += vars_[idx + 2]
        return -total

    constraints = []
    for i in range(n):
        def constraint1(vars_, i=i):
            idx = i * 3
            return vars_[idx] - vars_[idx + 2]

        def constraint2(vars_, i=i):
            idx = i * 3
            return 1 - (vars_[idx] + vars_[idx + 2])

        def constraint3(vars_, i=i):
            idx = i * 3
            return vars_[idx + 1] - vars_[idx + 2]

        def constraint4(vars_, i=i):
            idx = i * 3
            return 1 - (vars_[idx + 1] + vars_[idx + 2])

        constraints.append({"type": "ineq", "fun": constraint1})
        constraints.append({"type": "ineq", "fun": constraint2})
        constraints.append({"type": "ineq", "fun": constraint3})
        constraints.append({"type": "ineq", "fun": constraint4})

    for i in range(n):
        for j in range(i + 1, n):
            def constraint_pair(vars_, i=i, j=j):
                idx_i = i * 3
                idx_j = j * 3
                x_i, y_i, r_i = vars_[idx_i], vars_[idx_i + 1], vars_[idx_i + 2]
                x_j, y_j, r_j = vars_[idx_j], vars_[idx_j + 1], vars_[idx_j + 2]
                dist = np.sqrt((x_i - x_j) ** 2 + (y_i - y_j) ** 2)
                return dist - (r_i + r_j)

            constraints.append({"type": "ineq", "fun": constraint_pair})

    result = minimize(
        objective,
        variables_initial,
        method="SLSQP",
        constraints=constraints,
        options={
            "ftol": 1e-14,
            "maxiter": 1_000_000,
            "disp": False,
            "eps": 1e-12,
            "iprint": 0,
            "finite_diff_rel_step": np.sqrt(np.finfo(float).eps),
        },
    )

    optimized_vars = np.asarray(result.x, dtype=float)
    centers = []
    radii = []
    for i in range(n):
        idx = i * 3
        centers.append([optimized_vars[idx], optimized_vars[idx + 1]])
        radii.append(optimized_vars[idx + 2])

    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


# EVOLVE-BLOCK-END


def run_circle_packing():
    from openevolve.modular_utils.file_io_controller import save_search_results

    centers, radii, sum_radii = run_packing()
    current_solution = {"data": (centers.tolist(), radii.tolist())}
    save_search_results(
        best_perfect_solution=None,
        current_solution=current_solution,
        n_circles=N_CIRCLES,
        target_value=TARGET_VALUE,
    )
    return centers, radii, sum_radii


if __name__ == "__main__":
    from openevolve.modular_utils.evaluation_controller import get_current_problem_config
    from openevolve.modular_utils.file_io_controller import save_search_results

    PROBLEM_CONFIG = get_current_problem_config()
    N_CIRCLES = PROBLEM_CONFIG["core_parameters"]["n_circles"]
    TARGET_VALUE = PROBLEM_CONFIG["target_value"]
    PROBLEM_TYPE = PROBLEM_CONFIG["problem_type"]

    centers, radii, sum_radii = run_circle_packing()
    print(f"\nGenerated {PROBLEM_TYPE} packing:")
    print(f"Sum of radii: {sum_radii:.10f}")
    print(f"Target: {TARGET_VALUE} ({100 * sum_radii / TARGET_VALUE:.1f}% of target)")
