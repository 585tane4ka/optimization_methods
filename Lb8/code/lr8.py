import numpy as np
import matplotlib.pyplot as plt


class Function2DWithCounter:
   
    def __init__(self):
        self.f_calls = 0
        self.grad_calls = 0

    def reset(self):
        self.f_calls = 0
        self.grad_calls = 0

    def f(self, x: np.ndarray) -> float:
        self.f_calls += 1
        x1, x2 = float(x[0]), float(x[1])
        return x1 ** 2 + 2.0 * (x2 ** 2) + x1 * x2 + 6.0 * x1 + 10.0 * x2

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.grad_calls += 1
        x1, x2 = float(x[0]), float(x[1])
        g1 = 2.0 * x1 + x2 + 6.0
        g2 = 4.0 * x2 + x1 + 10.0
        return np.array([g1, g2], dtype=float)


def check_gradient_finite_diff(fn: Function2DWithCounter, x: np.ndarray, delta: float = 1e-5):
    
    g_exact = fn.grad(x)
    g_num = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        ei = np.zeros_like(x, dtype=float)
        ei[i] = 1.0
        g_num[i] = (fn.f(x + delta * ei) - fn.f(x - delta * ei)) / (2.0 * delta)
    fn.reset()
    return g_exact, g_num, float(np.max(np.abs(g_exact - g_num)))


def get_direction(g: np.ndarray, metric: str) -> np.ndarray:
    
    if metric == "sphere":
        return -g / np.linalg.norm(g, ord=2)
    if metric == "cube":
        return -np.sign(g)
    if metric == "octa":
        j = int(np.argmax(np.abs(g)))
        d = np.zeros_like(g, dtype=float)
        d[j] = -np.sign(g[j])
        return d
    raise ValueError(f"Невідома метрика: {metric}")


def gradient_descent_metric(
    fn: Function2DWithCounter,
    x0: np.ndarray,
    h0: float = 1.0,
    eps: float = 1e-2,
    metric: str = "sphere",
    h_min: float = 1e-10,
    max_iter: int = 5000,
):
    
    fn.reset()
    x = np.array(x0, dtype=float)
    fx = fn.f(x)
    h = float(h0)

    trajectory = [x.copy()]
    rows = []
    n_iters = 0

    for k in range(1, max_iter + 1):
        g = fn.grad(x)
        g_norm = float(np.linalg.norm(g, ord=2))

        if g_norm <= eps:
            break

        d = get_direction(g, metric)
        splits = 0

        while True:
            x_bar = x + h * d
            f_bar = fn.f(x_bar)
            if f_bar < fx:
                break
            h *= 0.5
            splits += 1
            if h < h_min:
                raise RuntimeError(f"Крок здрібнів менше h_min={h_min} на ітерації k={k}.")

        rows.append(
            {
                "k": k,
                "x": x.copy(),
                "F": fx,
                "g": g.copy(),
                "g_norm": g_norm,
                "d": d.copy(),
                "h": h,
                "splits": splits,
                "x_next": x_bar.copy(),
                "F_next": f_bar,
            }
        )

        x = x_bar
        fx = f_bar
        trajectory.append(x.copy())
        n_iters = k

    return {
        "metric": metric,
        "h0": h0,
        "x_star": x,
        "f_star": fx,
        "n": n_iters,
        "nF": fn.f_calls,
        "nG": fn.grad_calls,
        "rows": rows,
        "trajectory": np.array(trajectory),
    }


def print_iteration_table(res: dict, title: str):
    print(f"=== {title} (h0 = {res['h0']}) ===")
    print(
        f"{'k':>3} | {'x1^k':>9} {'x2^k':>9} | {'F(x^k)':>10} | "
        f"{'g1':>8} {'g2':>8} | {'||g||2':>8} | {'d1':>7} {'d2':>7} | "
        f"{'h':>7} | {'дробл':>5} | {'F(x^k+1)':>10}"
    )
    print("-" * 116)
    for r in res["rows"]:
        print(
            f"{r['k']:3d} | {r['x'][0]:9.4f} {r['x'][1]:9.4f} | {r['F']:10.4f} | "
            f"{r['g'][0]:8.3f} {r['g'][1]:8.3f} | {r['g_norm']:8.4f} | "
            f"{r['d'][0]:7.3f} {r['d'][1]:7.3f} | {r['h']:7.4f} | {r['splits']:5d} | {r['F_next']:10.4f}"
        )
    print(
        f"Підсумок: x* = ({res['x_star'][0]:.6f}; {res['x_star'][1]:.6f}), "
        f"F(x*) = {res['f_star']:.6f}, n = {res['n']}, NF = {res['nF']}, NgradF = {res['nG']}\n"
    )


def plot_contours_and_trajectories(fn: Function2DWithCounter, results_by_metric: dict, x_exact: np.ndarray, h0: float):
    """Графік ліній рівня F(x1, x2) з траєкторіями трьох метрик."""
    all_pts = np.vstack([res["trajectory"] for res in results_by_metric.values()] + [x_exact])
    pad = 1.2
    x1_min, x1_max = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
    x2_min, x2_max = all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad

    x1_grid = np.linspace(x1_min, x1_max, 300)
    x2_grid = np.linspace(x2_min, x2_max, 300)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z = X1 ** 2 + 2.0 * (X2 ** 2) + X1 * X2 + 6.0 * X1 + 10.0 * X2

    plt.figure(figsize=(8.5, 6.5))
    levels = np.geomspace(0.5, max(120.0, float(Z.max())), 12) - 16.0
    cs = plt.contour(X1, X2, Z, levels=levels, colors="#8b95b5", linewidths=0.9)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    styles = {
        "sphere": ("#1f4e99", "o-", f"Сферична (n={results_by_metric['sphere']['n']})"),
        "cube": ("#b86b11", "s-", f"Кубічна (n={results_by_metric['cube']['n']})"),
        "octa": ("#1d7a46", "^-", f"Октаедрична (n={results_by_metric['octa']['n']})"),
    }

    for key, (color, style, label) in styles.items():
        traj = results_by_metric[key]["trajectory"]
        plt.plot(traj[:, 0], traj[:, 1], style, color=color, linewidth=1.8, markersize=4.5, label=label)

    x0 = results_by_metric["sphere"]["trajectory"][0]
    plt.scatter([x0[0]], [x0[1]], color="black", s=60, zorder=6, label="Старт x0 = (4; -7)")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=70, zorder=6, label="Мінімум x* = (-2; -2)")

    plt.title(f"Варіант 1: лінії рівня F(x1, x2) та траєкторії спуску (h0 = {h0}, eps = 0.01)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    # Варіант № 1
    x0 = np.array([4.0, -7.0], dtype=float)
    x_exact = np.array([-2.0, -2.0], dtype=float)
    eps = 0.01

    fn = Function2DWithCounter()

    # 1. Перевірка похідних скінченними різницями при h = 1e-5
    g0, g_num, max_diff = check_gradient_finite_diff(fn, x0, delta=1e-5)
    print("=== ПЕРЕВІРКА ГРАДІЄНТА У СТАРТОВІЙ ТОЧЦІ x0 = (4; -7) ===")
    print(f"Аналітичний grad F(x0) = ({g0[0]:.6f}; {g0[1]:.6f})")
    print(f"Різницевий  grad F(x0) = ({g_num[0]:.6f}; {g_num[1]:.6f}), max похибка = {max_diff:.2e}")
    for m_code, m_name in [("sphere", "Сферична"), ("cube", "Кубічна"), ("octa", "Октаедрична")]:
        d0 = get_direction(g0, m_code)
        print(f"  {m_name:12s}: d0 = ({d0[0]:+.4f}; {d0[1]:+.4f}), <grad F(x0), d0> = {np.dot(g0, d0):+.4f}")
    print()

    # 2. Прогін для h0 = 1.0 та h0 = 0.7
    metric_names = [
        ("sphere", "СФЕРИЧНА МЕТРИКА"),
        ("cube", "КУБІЧНА МЕТРИКА"),
        ("octa", "ОКТАЕДРИЧНА МЕТРИКА"),
    ]

    all_runs = {}
    for h0 in [1.0, 0.7]:
        all_runs[h0] = {}
        for m_code, m_title in metric_names:
            res = gradient_descent_metric(fn, x0=x0, h0=h0, eps=eps, metric=m_code)
            all_runs[h0][m_code] = res
            if h0 == 1.0:
                print_iteration_table(res, m_title)

    # 3. Зведена таблиця результатів
    print("=== ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ (ВАРІАНТ 1, eps = 0.01) ===")
    print(
        f"{'h0':>4} | {'Метрика':<13} | {'n':>4} | {'NF':>4} | {'NgradF':>6} | "
        f"{'Разом':>6} | {'x1*':>9} {'x2*':>9} | {'||x* - x_точн||2':>16}"
    )
    print("-" * 92)
    for h0 in [1.0, 0.7]:
        for m_code, m_label in [("sphere", "Сферична"), ("cube", "Кубічна"), ("octa", "Октаедрична")]:
            r = all_runs[h0][m_code]
            err = float(np.linalg.norm(r["x_star"] - x_exact, ord=2))
            total_calls = r["nF"] + r["nG"]
            print(
                f"{h0:4.1f} | {m_label:<13} | {r['n']:4d} | {r['nF']:4d} | {r['nG']:6d} | "
                f"{total_calls:6d} | {r['x_star'][0]:9.5f} {r['x_star'][1]:9.5f} | {err:16.6f}"
            )
        print("-" * 92)

    # 4. Побудова графіків ліній рівня з траєкторіями для h0 = 1.0 та h0 = 0.7
    plot_contours_and_trajectories(fn, all_runs[1.0], x_exact, h0=1.0)
    plot_contours_and_trajectories(fn, all_runs[0.7], x_exact, h0=0.7)


if __name__ == "__main__":
    main()