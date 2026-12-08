import math


class FunctionCounter:
    """Счётчик вызовов целевой функции f(x)."""

    def __init__(self):
        self.count = 0

    def reset(self):
        self.count = 0

    def eval(self, x: float) -> float:
        if x <= 0:
            raise ValueError("Аргумент x должен быть > 0 для ln(x).")
        self.count += 1
        return (4.0 * x + 0.5 * (x ** 2)) * math.log(x) - 0.25 * (x ** 2) - 8.0 * x


def svenn_interval(fc: FunctionCounter, x0: float = 1.95, delta0: float = 0.2):
    """Локализация начального интервала [a0, b0] алгоритмом Свенна (из ЛР 1-2)."""
    fc.reset()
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
            return a0, b0, fc.count
        delta = -delta
        x_prev, f_prev = x0, fk
        xk, fk = x_left, f_left
        k = 1
    else:
        delta = abs(delta)
        x_prev, f_prev = x0, fk
        xk, fk = x_right, f_right
        k = 1

    while True:
        x_next = xk + (2 ** k) * delta
        f_next = fc.eval(x_next)
        if f_next >= fk:
            a0, b0 = sorted([x_prev, x_next])
            return a0, b0, fc.count
        x_prev, f_prev = xk, fk
        xk, fk = x_next, f_next
        k += 1


def golden_section(fc: FunctionCounter, a0: float, b0: float, eps: float = 1e-3):
    """
    Метод золотого перерізу с наследованием пробной точки.
    Возвращает (x_star, f_star, rows, nf).
    """
    fc.reset()
    tau = (math.sqrt(5.0) - 1.0) / 2.0  # ~ 0.618034
    one_minus_tau = 1.0 - tau           # ~ 0.381966

    a, b = a0, b0
    L0 = b - a

    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = fc.eval(x1)
    f2 = fc.eval(x2)

    k = 0
    rows = []

    while (b - a) > eps:
        k += 1
        Lk_before = b - a
        if f1 <= f2:
            decision = "f1 <= f2 -> b=x2, унаследована x2"
            b = x2
            x2, f2 = x1, f1
            x1 = a + one_minus_tau * (b - a)
            f1 = fc.eval(x1)
        else:
            decision = "f1 > f2 -> a=x1, унаследована x1"
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = fc.eval(x2)

        Lk_after = b - a
        ratio = Lk_after / Lk_before
        rows.append((k, a, b, x1, x2, f1, f2, Lk_after, ratio, decision))

    nf = fc.count
    x_star = 0.5 * (a + b)
    f_star = fc.eval(x_star)
    eta = (Lk_after / L0) ** (1.0 / nf)
    return x_star, f_star, rows, nf, eta


def dichotomy_for_compare(fc: FunctionCounter, a0: float, b0: float, eps: float = 1e-3):
    fc.reset()
    a, b = a0, b0
    L0 = b - a
    delta_eps = min(eps * 0.1, 1e-5)
    while (b - a) > eps:
        mid = 0.5 * (a + b)
        x1 = mid - 0.5 * delta_eps
        x2 = x1 + delta_eps
        f1 = fc.eval(x1)
        f2 = fc.eval(x2)
        if f1 < f2:
            b = x2
        else:
            a = x1
    nf = fc.count
    eta = ((b - a) / L0) ** (1.0 / nf)
    return 0.5 * (a + b), nf, eta


def half_division_for_compare(fc: FunctionCounter, a0: float, b0: float, eps: float = 1e-3):
    fc.reset()
    a, b = a0, b0
    L0 = b - a
    L = L0
    xm = 0.5 * (a + b)
    fm = fc.eval(xm)
    while L > eps:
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
    nf = fc.count
    eta = (L / L0) ** (1.0 / nf)
    return 0.5 * (a + b), nf, eta


def main():
    x0 = 1.95
    delta0 = 0.2
    eps = 1e-3

    fc = FunctionCounter()
    a0, b0, svenn_nf = svenn_interval(fc, x0=x0, delta0=delta0)
    print(f"Свенн (вариант 1): [a0, b0] = [{a0:.4f}, {b0:.4f}], L0 = {b0 - a0:.4f}, Nf = {svenn_nf}\n")

    x_gs, f_gs, gs_rows, gs_nf, gs_eta = golden_section(fc, a0, b0, eps=eps)
    print("=== МЕТОД ЗОЛОТОГО ПЕРЕРЕЗУ ===")
    for k, ak, bk, x1, x2, f1, f2, Lk, ratio, dec in gs_rows:
        print(
            f"k={k:2d} | [{ak:.4f}, {bk:.4f}] | x1={x1:.4f} x2={x2:.4f} | "
            f"f1={f1:.5f} f2={f2:.5f} | L={Lk:.5f} | L/Lprev={ratio:.3f} | {dec}"
        )
    print(f"x* = {x_gs:.5f}, f(x*) = {f_gs:.5f}, Nf = {gs_nf}, eta = {gs_eta:.4f}\n")

    x_d, nf_d, eta_d = dichotomy_for_compare(fc, a0, b0, eps=eps)
    x_h, nf_h, eta_h = half_division_for_compare(fc, a0, b0, eps=eps)
    print("=== СРАВНЕНИЕ ПРИ eps =", eps, "===")
    print(f"Золотое сечение:    x*={x_gs:.5f}, Nf={gs_nf:2d}, eta={gs_eta:.4f}")
    print(f"Дихотомия:          x*={x_d:.5f}, Nf={nf_d:2d}, eta={eta_d:.4f}")
    print(f"Половинное деление: x*={x_h:.5f}, Nf={nf_h:2d}, eta={eta_h:.4f}")


if __name__ == "__main__":
    main()