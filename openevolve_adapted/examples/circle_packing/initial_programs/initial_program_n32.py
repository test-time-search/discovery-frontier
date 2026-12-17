# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


N_CIRCLES = 32
TARGET_VALUE = 2.940
PROBLEM_TYPE = "circle_packing_n32"


def validate_packing(centers, radii, tol=1e-12):
    n = len(radii)
    for i in range(n):
        x_i, y_i = centers[i]
        r_i = radii[i]
        if x_i - r_i < -tol or x_i + r_i > 1 + tol:
            return False
        if y_i - r_i < -tol or y_i + r_i > 1 + tol:
            return False
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < radii[i] + radii[j] - tol:
                return False
    return True


def run_packing():
    n = N_CIRCLES
    r_initial = 1.0 / (2.0 + 5.0 * np.sqrt(3))

    centers = []
    for row in range(6):
        y = r_initial * (1 + row * np.sqrt(3))
        if row % 2 == 0:
            x_start = (1.0 - 9.0 * r_initial) / 2
        else:
            x_start = (1.0 - 9.0 * r_initial) / 2 + r_initial
        for col in range(5):
            x = x_start + col * 2 * r_initial
            centers.append([x, y])

    extra_x = 1.0 - r_initial - 0.0005
    extra_y_top = 0.5
    extra_y_bottom = r_initial + 0.0005
    centers.append([extra_x, extra_y_top])
    centers.append([extra_x, extra_y_bottom])

    radii = [r_initial] * n
    x0 = np.concatenate([np.array(centers).ravel(), np.array(radii)])

    def objective(x):
        radii_flat = x[n * 2 :]
        return -np.sum(radii_flat)

    def constraint_boundary(x):
        centers_flat = x[: n * 2].reshape(n, 2)
        radii_flat = x[n * 2 :]
        constraints = []
        epsilon = 1e-12
        for i in range(n):
            x_i, y_i = centers_flat[i]
            r_i = radii_flat[i]
            constraints.append(x_i - r_i + epsilon)
            constraints.append(1 + epsilon - x_i - r_i)
            constraints.append(y_i - r_i + epsilon)
            constraints.append(1 + epsilon - y_i - r_i)
        return np.array(constraints)

    def constraint_overlap(x):
        centers_flat = x[: n * 2].reshape(n, 2)
        radii_flat = x[n * 2 :]
        constraints = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers_flat[i, 0] - centers_flat[j, 0]
                dy = centers_flat[i, 1] - centers_flat[j, 1]
                dist = np.sqrt(dx ** 2 + dy ** 2)
                constraints.append(dist - radii_flat[i] - radii_flat[j] + 1e-12)
        return np.array(constraints)

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda x: constraint_boundary(x)},
            {"type": "ineq", "fun": lambda x: constraint_overlap(x)},
        ],
        tol=1e-10,
        options={"disp": False, "maxiter": 200_000, "ftol": 1e-12, "eps": 1e-8},
    )

    optimized_x = result.x if result.success else x0
    centers_opt = optimized_x[: n * 2].reshape(n, 2)
    radii_opt = optimized_x[n * 2 :]

    if result.success and not validate_packing(centers_opt, radii_opt):
        centers_opt = np.array(centers, dtype=float)
        radii_opt = np.array(radii, dtype=float)

    sum_radii = float(np.sum(radii_opt))
    return np.asarray(centers_opt, dtype=float), np.asarray(radii_opt, dtype=float), sum_radii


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
