import math
import numpy as np
import matplotlib.pyplot as plt


class FunctionWithCounter:
    """Обгортка цільової функції для підрахунку кількості звернень NF."""

    def __init__(self, func, name: str = "F"):
        self.func = func
        self.name = name
        self.calls = 0

    def reset(self):
        self.calls = 0

    def __call__(self, x: np.ndarray) -> float:
        self.calls += 1
        return float(self.func(x))


def f_variant1(x: np.ndarray) -> float:
    x1, x2 = float(x[0]), float(x[1])
    return x1 ** 2 + 2.0 * (x2 ** 2) + x1 * x2 + 6.0 * x1 + 10.0 * x2


def grad_variant1(x: np.ndarray) -> np.ndarray:
    x1, x2 = float(x[0]), float(x[1])
    return np.array([2.0 * x1 + x2 + 6.0, 4.0 * x2 + x1 + 10.0], dtype=float)


def g_nonsmooth(x: np.ndarray) -> float:
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * abs(x1 - 1.0) + 3.0 * abs(x2 + 2.0) + 0.5 * ((x1 - 1.0) ** 2)


def f_rosenbrock(x: np.ndarray) -> float:
    x1, x2 = float(x[0]), float(x[1])
    return (1.0 - x1) ** 2 + 100.0 * ((x2 - x1 ** 2) ** 2)


def explore(F: FunctionWithCounter, y: np.ndarray, Fy: float, delta: float):
    """Дія 1 (крок 3): дослідний пошук навколо точки y кроком delta по кожній координаті."""
    z = y.copy()
    Fz = Fy
    probes = 0

    for i in range(len(z)):
        t = z.copy()
        t[i] += delta
        Ft = F(t)
        probes += 1
        if Ft < Fz:
            z, Fz = t, Ft
            continue

        t = z.copy()
        t[i] -= delta
        Ft = F(t)
        probes += 1
        if Ft < Fz:
            z, Fz = t, Ft

    return z, Fz, probes


def hooke_jeeves(F: FunctionWithCounter, x0, delta0: float = 1.0, eps: float = 0.01, max_steps: int = 2000):
    """
    Метод прямого пошуку Хука-Дживса (кроки 1-7).
    Повертає словник із результатами, базовими точками та повним протоколом дій.
    """
    F.reset()
    base = np.array(x0, dtype=float)
    Fb = F(base)
    y = base.copy()
    Fy = Fb
    delta = float(delta0)
    from_pattern = False
    k = 0

    bases = [base.copy()]
    protocol = []

    for _ in range(max_steps):
        origin_kind = "зі зразка" if from_pattern else "із бази"
        y_start = y.copy()
        Fy_start = Fy

        z, Fz, probes = explore(F, y, Fy, delta)
        protocol.append(
            {
                "k": k,
                "action": f"дослідний {origin_kind}",
                "from": y_start,
                "F_from": Fy_start,
                "delta": delta,
                "to": z.copy(),
                "F_to": Fz,
                "probes": probes,
                "NF": F.calls,
            }
        )

        if Fz < Fb:
            # Крок 4-5: успіх -> нова база та стрибок за зразком
            y = z + (z - base)
            Fy = F(y)
            base = z.copy()
            Fb = Fz
            from_pattern = True
            k += 1
            bases.append(base.copy())
            protocol.append(
                {
                    "k": k,
                    "action": "нова база + зразок",
                    "from": base.copy(),
                    "F_from": Fb,
                    "delta": delta,
                    "to": y.copy(),
                    "F_to": Fy,
                    "probes": 1,
                    "NF": F.calls,
                }
            )
        elif from_pattern:
            # Крок 6: невдача зі зразка -> повернення в базу
            y = base.copy()
            Fy = Fb
            from_pattern = False
            protocol.append(
                {
                    "k": k,
                    "action": "повернення в базу",
                    "from": y_start,
                    "F_from": Fy_start,
                    "delta": delta,
                    "to": base.copy(),
                    "F_to": Fb,
                    "probes": 0,
                    "NF": F.calls,
                }
            )
        else:
            # Крок 7: невдача з бази -> дроблення кроку delta / 2
            delta *= 0.5
            stop_now = delta < eps
            protocol.append(
                {
                    "k": k,
                    "action": "дроблення delta/2 -> СТОП" if stop_now else "дроблення delta/2",
                    "from": base.copy(),
                    "F_from": Fb,
                    "delta": delta,
                    "to": base.copy(),
                    "F_to": Fb,
                    "probes": 0,
                    "NF": F.calls,
                }
            )
            if stop_now:
                break

    return {
        "x_star": base,
        "f_star": Fb,
        "bases_count": k,
        "NF": F.calls,
        "bases": np.array(bases),
        "protocol": protocol,
    }


def spherical_descent_compare(x0: np.ndarray, h0: float = 1.0, eps: float = 0.01):
    """Сферична метрика з ЛР 8 для зведеної таблиці та графіка."""
    F = FunctionWithCounter(f_variant1, "F")
    x = np.array(x0, dtype=float)
    fx = F(x)
    h = float(h0)
    g_calls = 0
    traj = [x.copy()]

    for _ in range(5000):
        g = grad_variant1(x)
        g_calls += 1
        gn = float(np.linalg.norm(g, ord=2))
        if gn <= eps:
            break
        d = -g / gn
        while True:
            xb = x + h * d
            fb = F(xb)
            if fb < fx:
                break
            h *= 0.5
        x, fx = xb, fb
        traj.append(x.copy())

    return {"x_star": x, "f_star": fx, "n": len(traj) - 1, "NF": F.calls, "NG": g_calls, "traj": np.array(traj)}


def fletcher_reeves_compare(x0: np.ndarray, eps: float = 0.01):
    """Метод Флетчера-Рівза з ЛР 9 для зведеної таблиці та графіка."""
    F = FunctionWithCounter(f_variant1, "F")
    x = np.array(x0, dtype=float)
    g = grad_variant1(x)
    g_calls = 1
    d = -g.copy()
    traj = [x.copy()]
    k = 0
    tau = (math.sqrt(5.0) - 1.0) / 2.0

    while k < 200:
        if float(np.linalg.norm(g, ord=2)) <= eps:
            break
        phi = lambda h: F(x + h * d)
        # Свенн + золотий переріз
        a, b, step = 0.0, 0.01, 0.01
        f_prev, f_cur = phi(a), phi(b)
        if f_cur < f_prev:
            while True:
                step *= 2.0
                h_next = b + step
                f_next = phi(h_next)
                if f_next >= f_cur:
                    b = h_next
                    break
                a, f_prev = b, f_cur
                b, f_cur = h_next, f_next
        x1, x2 = b - tau * (b - a), a + tau * (b - a)
        f1, f2 = phi(x1), phi(x2)
        while abs(b - a) > 1e-6:
            if f1 < f2:
                b, x2, f2 = x2, x1, f1
                x1 = b - tau * (b - a)
                f1 = phi(x1)
            else:
                a, x1, f1 = x1, x2, f2
                x2 = a + tau * (b - a)
                f2 = phi(x2)
        h_opt = 0.5 * (a + b)

        x_next = x + h_opt * d
        g_next = grad_variant1(x_next)
        g_calls += 1
        beta = 0.0 if ((k + 1) % 2 == 0) else float(np.dot(g_next, g_next) / np.dot(g, g))
        d = -g_next + beta * d
        x, g = x_next, g_next
        traj.append(x.copy())
        k += 1

    f_star = F(x)
    return {"x_star": x, "f_star": f_star, "n": k, "NF": F.calls, "NG": g_calls, "traj": np.array(traj)}


def plot_variant1_comparison(res_hj: dict, res_sph: dict, res_fr: dict, x_exact: np.ndarray):
    """Графік ліній рівня F(x1, x2) з траєкторією базових точок Хука-Дживса та методами ЛР 8-9."""
    all_pts = np.vstack([res_hj["bases"], res_sph["traj"], res_fr["traj"], x_exact])
    pad = 1.2
    x1_min, x1_max = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
    x2_min, x2_max = all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad

    x1_g = np.linspace(x1_min, x1_max, 300)
    x2_g = np.linspace(x2_min, x2_max, 300)
    X1, X2 = np.meshgrid(x1_g, x2_g)
    Z = X1 ** 2 + 2.0 * (X2 ** 2) + X1 * X2 + 6.0 * X1 + 10.0 * X2

    plt.figure(figsize=(8.5, 6.5))
    levels = np.geomspace(0.5, max(120.0, float(Z.max() + 16.0)), 12) - 16.0
    cs = plt.contour(X1, X2, Z, levels=levels, colors="#8b95b5", linewidths=0.9)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    plt.plot(
        res_sph["traj"][:, 0], res_sph["traj"][:, 1], "o-", color="#1f4e99", linewidth=1.5, markersize=4.2,
        label=f"Сферична з дробленням, ЛР 8 (n={res_sph['n']})"
    )
    plt.plot(
        res_fr["traj"][:, 0], res_fr["traj"][:, 1], "^--", color="#156b3c", linewidth=1.8, markersize=5.5,
        label=f"Флетчер–Рівз, ЛР 9 (n={res_fr['n']})"
    )
    plt.plot(
        res_hj["bases"][:, 0], res_hj["bases"][:, 1], "s-", color="#a33319", linewidth=2.2, markersize=6.0,
        label=f"Хук–Дживс, Δ0=1 (баз: {res_hj['bases_count']})"
    )

    plt.scatter([res_hj["bases"][0, 0]], [res_hj["bases"][0, 1]], color="black", s=65, zorder=6, label="Старт x(0) = (4; -7)")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=75, zorder=6, label="Мінімум x* = (-2; -2)")

    plt.title("ЛР 10: лінії рівня F(x1, x2) та траєкторія базових точок")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    x0 = np.array([4.0, -7.0], dtype=float)
    x_exact = np.array([-2.0, -2.0], dtype=float)
    eps = 0.01

    # 1. Прогін варіанта 1 з delta0 = 1.0 та повний протокол (пункт 3)
    F1 = FunctionWithCounter(f_variant1, "F_var1")
    res_hj_1 = hooke_jeeves(F1, x0=x0, delta0=1.0, eps=eps)

    print("=== 1. ПРОТОКОЛ ПРОГОНУ ХУКА-ДЖИВСА (ВАРІАНТ 1, delta0 = 1.0, eps = 0.01) ===")
    print(f"{'k':>2} | {'Дія':<25} | {'Звідки':>17} | {'F_звідки':>10} | {'delta':>7} | {'Куди':>17} | {'F_куди':>10} | {'проб':>4} | {'NF':>4}")
    print("-" * 116)
    for row in res_hj_1["protocol"]:
        p_from = f"({row['from'][0]:6.2f};{row['from'][1]:6.2f})"
        p_to = f"({row['to'][0]:6.2f};{row['to'][1]:6.2f})"
        print(
            f"{row['k']:2d} | {row['action']:<25} | {p_from:>17} | {row['F_from']:10.4f} | "
            f"{row['delta']:7.4f} | {p_to:>17} | {row['F_to']:10.4f} | {row['probes']:4d} | {row['NF']:4d}"
        )

    # 2. Другий прогін з delta0 = 0.7 (ефект ґратки, пункт 4)
    res_hj_07 = hooke_jeeves(F1, x0=x0, delta0=0.7, eps=eps)
    print("\n=== 2. ПОРІВНЯННЯ delta0 = 1.0 ТА delta0 = 0.7 (ЕФЕКТ ҐРАТКИ) ===")
    for label, r in [("delta0 = 1.0", res_hj_1), ("delta0 = 0.7", res_hj_07)]:
        err = float(np.linalg.norm(r["x_star"] - x_exact, ord=2))
        print(
            f"{label}: x* = ({r['x_star'][0]:.5f}; {r['x_star'][1]:.5f}), F(x*) = {r['f_star']:.6f}, "
            f"баз = {r['bases_count']}, NF = {r['NF']}, похибка = {err:.6e}"
        )

    # 3. Негладка функція G зі слайда 12 (пункт 5)
    FG = FunctionWithCounter(g_nonsmooth, "G_nonsmooth")
    res_g = hooke_jeeves(FG, x0=[5.0, -3.0], delta0=1.0, eps=0.01)
    err_g = float(np.linalg.norm(res_g["x_star"] - np.array([1.0, -2.0]), ord=2))
    print("\n=== 3. НЕГЛАДКА ФУНКЦІЯ G(x1, x2) З МОДУЛЯМИ (СТАРТ (5; -3)) ===")
    print(
        f"Знайдено: x* = ({res_g['x_star'][0]:.5f}; {res_g['x_star'][1]:.5f}), "
        f"G(x*) = {res_g['f_star']:.6f}, баз = {res_g['bases_count']}, NF = {res_g['NF']}, похибка = {err_g:.2e}"
    )

    # 4. Функція Розенброка: пастка зупинки при eps = 0.01 vs eps = 1e-4 (пункт 6)
    FR = FunctionWithCounter(f_rosenbrock, "Rosenbrock")
    res_ros_01 = hooke_jeeves(FR, x0=[-1.2, 1.0], delta0=1.0, eps=0.01)
    res_ros_1e4 = hooke_jeeves(FR, x0=[-1.2, 1.0], delta0=1.0, eps=1e-4)
    print("\n=== 4. ФУНКЦІЯ РОЗЕНБРОКА З (-1.2; 1): ПАСТКА КРИТЕРІЮ ЗУПИНКИ ===")
    print(
        f"eps = 0.01: x* = ({res_ros_01['x_star'][0]:.4f}; {res_ros_01['x_star'][1]:.4f}), "
        f"f = {res_ros_01['f_star']:.5f}, баз = {res_ros_01['bases_count']}, NF = {res_ros_01['NF']} (зупинився в яру)"
    )
    print(
        f"eps = 1e-4: x* = ({res_ros_1e4['x_star'][0]:.4f}; {res_ros_1e4['x_star'][1]:.4f}), "
        f"f = {res_ros_1e4['f_star']:.2e}, баз = {res_ros_1e4['bases_count']}, NF = {res_ros_1e4['NF']} (дійшов до (1; 1))"
    )

    # 5. Зведена таблиця порівняння з методами ЛР 8 та ЛР 9 (пункт 7)
    res_sph = spherical_descent_compare(x0=x0, h0=1.0, eps=eps)
    res_fr = fletcher_reeves_compare(x0=x0, eps=eps)

    print("\n=== 5. ЗВЕДЕНА ТАБЛИЦЯ МЕТОДІВ ===")
    print(f"{'Метод':<32} | {'Потрібно':<10} | {'ітер/баз':>8} | {'NF':>4} | {'NgradF':>6} | {'Звернень':>8} | {'Похибка':>10}")
    print("-" * 92)
    rows_cmp = [
        ("Сферична, дроблення (ЛР 8)", "grad F", res_sph["n"], res_sph["NF"], res_sph["NG"], res_sph["NF"] + res_sph["NG"], np.linalg.norm(res_sph["x_star"] - x_exact)),
        ("Флетчер–Рівз (ЛР 9)", "grad F", res_fr["n"], res_fr["NF"], res_fr["NG"], res_fr["NF"] + res_fr["NG"], np.linalg.norm(res_fr["x_star"] - x_exact)),
        ("Хук–Дживс, delta0 = 1.0", "лише F", res_hj_1["bases_count"], res_hj_1["NF"], 0, res_hj_1["NF"], np.linalg.norm(res_hj_1["x_star"] - x_exact)),
        ("Хук–Дживс, delta0 = 0.7", "лише F", res_hj_07["bases_count"], res_hj_07["NF"], 0, res_hj_07["NF"], np.linalg.norm(res_hj_07["x_star"] - x_exact)),
    ]
    for name, req, itb, nf, ng, tot, err in rows_cmp:
        print(f"{name:<32} | {req:<10} | {itb:8d} | {nf:4d} | {ng:6d} | {tot:8d} | {err:10.2e}")

    # 6. Графік ліній рівня з траєкторіями
    plot_variant1_comparison(res_hj_1, res_sph, res_fr, x_exact)


if __name__ == "__main__":
    main()