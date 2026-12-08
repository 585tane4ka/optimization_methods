import math


class FunctionCounter:
    """Обёртка над f(x) для подсчёта числа вычислений целевой функции."""

    def __init__(self):
        self.count = 0

    def reset(self):
        self.count = 0

    def eval(self, x: float) -> float:
        if x <= 0:
            raise ValueError("Аргумент x должен быть > 0 для ln(x).")
        self.count += 1
        return (4.0 * x + 0.5 * (x ** 2)) * math.log(x) - 0.25 * (x ** 2) - 8.0 * x


def svenn_algorithm(fc: FunctionCounter, x0: float, delta0: float = 0.2):
    """Алгоритм Свенна: находит начальный интервал локализации [a0, b0]."""
    fc.reset()
    history = []

    delta = delta0
    xk = x0
    fk = fc.eval(xk)

    x_right = x0 + delta
    f_right = fc.eval(x_right)

    if f_right >= fk:
        x_left = x0 - delta
        f_left = fc.eval(x_left)
        if f_left >= fk:
            a0, b0 = min(x_left, x_right), max(x_left, x_right)
            history.append((0, delta, x0, fk, None, (a0, b0)))
            return a0, b0, history, fc.count

        delta = -delta
        history.append((0, delta0, x0, fk, None, None))
        history.append((1, delta, x_left, f_left, True, None))
        x_prev, f_prev = x0, fk
        xk, fk = x_left, f_left
        k = 1
    else:
        delta = abs(delta)
        history.append((0, delta0, x0, fk, None, None))
        history.append((1, delta, x_right, f_right, True, None))
        x_prev, f_prev = x0, fk
        xk, fk = x_right, f_right
        k = 1

    while True:
        x_next = xk + (2 ** k) * delta
        f_next = fc.eval(x_next)
        improved = f_next < fk

        if not improved:
            a0, b0 = sorted([x_prev, x_next])
            history.append((k + 1, delta, x_next, f_next, False, (a0, b0)))
            return a0, b0, history, fc.count

        history.append((k + 1, delta, x_next, f_next, True, None))
        x_prev, f_prev = xk, fk
        xk, fk = x_next, f_next
        k += 1


def dichotomy_method(fc: FunctionCounter, a0: float, b0: float, sigma: float = 1e-3, eps: float = 1e-4):
    """Метод дихотомии на интервале [a0, b0]."""
    fc.reset()
    a, b = a0, b0
    k = 0
    rows = []

    while (b - a) > sigma:
        k += 1
        mid = 0.5 * (a + b)
        x1 = mid - 0.5 * eps
        x2 = x1 + eps
        f1 = fc.eval(x1)
        f2 = fc.eval(x2)

        if f1 < f2:
            b = x2
        elif f1 > f2:
            a = x1
        else:
            a, b = x1, x2

        rows.append((k, x1, x2, f1, f2, a, b, b - a))

    x_star = 0.5 * (a + b)
    f_star = fc.eval(x_star)
    return x_star, f_star, rows, fc.count


def half_division_method(fc: FunctionCounter, a0: float, b0: float, sigma: float = 1e-3):
    """Метод половинного деления на интервале [a0, b0]."""
    fc.reset()
    a, b = a0, b0
    L = b - a
    xm = 0.5 * (a + b)
    fm = fc.eval(xm)
    k = 0
    rows = []

    while L > sigma:
        k += 1
        x1 = a + L / 4.0
        x2 = b - L / 4.0
        f1 = fc.eval(x1)
        f2 = fc.eval(x2)

        if f1 < fm:
            b = xm
            xm = x1
            fm = f1
        elif f2 < fm:
            a = xm
            xm = x2
            fm = f2
        else:
            a = x1
            b = x2

        L = b - a
        rows.append((k, x1, xm, x2, f1, fm, f2, a, b, L))

    x_star = 0.5 * (a + b)
    f_star = fc.eval(x_star)
    return x_star, f_star, rows, fc.count


def main():
    x0 = 1.95
    delta0 = 0.2
    sigma = 1e-3
    eps = 1e-4

    fc = FunctionCounter()

    a0, b0, svenn_hist, svenn_evals = svenn_algorithm(fc, x0=x0, delta0=delta0)
    print("=== 1. АЛГОРИТМ СВЕННА ===")
    for step_k, d, xk, fxk, cond, interval in svenn_hist:
        print(f"k={step_k} | d={d:.2f} | x={xk:.4f} | f={fxk:.5f} | <prev={cond} | [a0,b0]={interval}")
    print(f"Интервал: [{a0:.4f}, {b0:.4f}], L0={b0 - a0:.4f}, вычислений f(x): {svenn_evals}\n")

    x_dich, f_dich, dich_rows, dich_evals = dichotomy_method(fc, a0, b0, sigma=sigma, eps=eps)
    print("=== 2. МЕТОД ДИХОТОМИИ ===")
    for k, x1, x2, f1, f2, ak, bk, Lk in dich_rows:
        print(
            f"k={k:2d} | x1={x1:.4f} x2={x2:.4f} | f1={f1:.5f} f2={f2:.5f} | "
            f"[{ak:.4f}, {bk:.4f}] | L={Lk:.5f}"
        )
    print(f"x*={x_dich:.5f}, f(x*)={f_dich:.5f}, вычислений f(x): {dich_evals}\n")

    x_half, f_half, half_rows, half_evals = half_division_method(fc, a0, b0, sigma=sigma)
    print("=== 3. МЕТОД ПОЛОВИННОГО ДЕЛЕНИЯ ===")
    for k, x1, xm, x2, f1, fm, f2, ak, bk, Lk in half_rows:
        print(
            f"k={k:2d} | x1={x1:.4f} xm={xm:.4f} x2={x2:.4f} | "
            f"f1={f1:.5f} fm={fm:.5f} f2={f2:.5f} | [{ak:.4f}, {bk:.4f}] | L={Lk:.5f}"
        )
    print(f"x*={x_half:.5f}, f(x*)={f_half:.5f}, вычислений f(x): {half_evals}")


if __name__ == "__main__":
    main()