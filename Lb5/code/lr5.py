import math


class FunctionCounter:
   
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


def powell_method(
    fc: FunctionCounter,
    x1: float,
    dx: float,
    sigma_x: float = 1e-3,
    sigma_f: float = 1e-2,
    max_iter: int = 50,
):
   
    fc.reset()

    # Шаг 2-3: старт — 3 вычисления f(x)
    x2 = x1 + dx
    f1 = fc.eval(x1)
    f2 = fc.eval(x2)
    x3 = (x1 + 2.0 * dx) if (f1 > f2) else (x1 - dx)
    f3 = fc.eval(x3)

    xs = [x1, x2, x3]
    fs = [f1, f2, f3]
    rows = []
    n_iters = 0

    for k in range(1, max_iter + 1):
        n_iters = k
        cur_x1, cur_x2, cur_x3 = xs[0], xs[1], xs[2]
        cur_f1, cur_f2, cur_f3 = fs[0], fs[1], fs[2]

        # Защита от совпадения точек перед делением
        if (
            abs(cur_x2 - cur_x1) <= 1e-12
            or abs(cur_x3 - cur_x1) <= 1e-12
            or abs(cur_x3 - cur_x2) <= 1e-12
        ):
            raise RuntimeError("Точки тройки совпали; измените шаг dx и перезапустите.")

        # Шаг 4: поиск худшей и лучшей точек в текущей тройке
        i_min = min(range(3), key=lambda i: fs[i])
        i_max = max(range(3), key=lambda i: fs[i])
        x_min, f_min = xs[i_min], fs[i_min]
        x_max, f_max = xs[i_max], fs[i_max]

        # Шаг 5: коэффициенты интерполяционного многочлена Ньютона a1, a2
        a1 = (cur_f2 - cur_f1) / (cur_x2 - cur_x1)
        a2 = (((cur_f3 - cur_f1) / (cur_x3 - cur_x1)) - a1) / (cur_x3 - cur_x2)

        # Шаг 6: вершина параболы либо шаг «от горба» при a2 < 0
        if abs(a2) <= 1e-15:
            raise RuntimeError("a2 == 0 (точки лежат на одной прямой); измените шаг dx.")
        elif a2 > 0:
            x_tilde = -a1 / (2.0 * a2) + 0.5 * (cur_x1 + cur_x2)
            mode = "парабола"
        else:
            x_tilde = 2.0 * x_min - x_max
            mode = "от горба (a2<0)"

        f_tilde = fc.eval(x_tilde)
        df_err = abs(f_min - f_tilde)
        dx_err = abs(x_min - x_tilde)

        # Шаг 7: проверка обоих условий остановки
        if df_err <= sigma_f and dx_err <= sigma_x:
            action = f"СТОП ({mode})"
            rows.append(
                (k, cur_x1, cur_x2, cur_x3, cur_f1, cur_f2, cur_f3, a1, a2, x_tilde, f_tilde, df_err, dx_err, action)
            )
            return x_tilde, f_tilde, rows, fc.count, n_iters

        # Шаг 8: замена худшей точки без пересортировки
        replaced_names = ["x1", "x2", "x3"]
        action = f"{replaced_names[i_max]}<-x~ ({mode})"
        xs[i_max] = x_tilde
        fs[i_max] = f_tilde
        rows.append(
            (k, cur_x1, cur_x2, cur_x3, cur_f1, cur_f2, cur_f3, a1, a2, x_tilde, f_tilde, df_err, dx_err, action)
        )

    i_best = min(range(3), key=lambda i: fs[i])
    return xs[i_best], fs[i_best], rows, fc.count, n_iters


def main():
    x0 = 1.95
    delta0 = 0.2
    sigma_x = 1e-3
    sigma_f = 1e-2

    fc = FunctionCounter()
    a0, b0, svenn_nf = svenn_interval(fc, x0=x0, delta0=delta0)
    x1 = a0
    dx = 0.25 * (b0 - a0)  # доля длины интервала Свенна (0.1)

    print(f"Свенн : [a0, b0] = [{a0:.4f}, {b0:.4f}], Nf = {svenn_nf}")
    print(f"Старт Пауэлла: x1={x1:.4f}, dx={dx:.4f}, sigma_x={sigma_x}, sigma_f={sigma_f}\n")

    x_star, f_star, rows, nf, n_iters = powell_method(
        fc, x1=x1, dx=dx, sigma_x=sigma_x, sigma_f=sigma_f
    )

    print("=== МЕТОД ПАУЭЛЛА (ТАБЛИЦА 4.7) ===")
    for k, x_a, x_b, x_c, f_a, f_b, f_c, a1, a2, xt, ft, dfe, dxe, act in rows:
        print(
            f"k={k} | x=({x_a:.4f},{x_b:.4f},{x_c:.4f}) | f=({f_a:.4f},{f_b:.4f},{f_c:.4f}) | "
            f"a1={a1:.3f} a2={a2:.3f} | x~={xt:.5f} f~={ft:.5f} | "
            f"df={dfe:.5f} dx={dxe:.5f} | {act}"
        )

    print(
        f"\nx* = {x_star:.6f}, f(x*) = {f_star:.6f}, итераций n = {n_iters}, "
        f"Nf = {nf} (проверка n+3 = {n_iters + 3})"
    )


if __name__ == "__main__":
    main()