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


def build_fibonacci_table(target_r: float):
    
    fib = [0, 1, 1]
    while fib[-1] < target_r:
        fib.append(fib[-1] + fib[-2])

    n_val = len(fib) - 1
    search_rows = []
    for idx in range(1, len(fib)):
        search_rows.append((idx, fib[idx], fib[idx] >= target_r))
    return fib, n_val, search_rows


def fibonacci_method(fc: FunctionCounter, a0: float, b0: float, eps: float = 1e-3):
   
    fc.reset()
    a, b = a0, b0
    l0 = b - a
    r_req = l0 / eps
    fib, n_val, search_rows = build_fibonacci_table(r_req)
    delta = eps / 10.0

    rows = []
    for k in range(n_val - 2):
        m = n_val - k
        if m > 3:
            frac1 = f"{fib[m - 2]}/{fib[m]}"
            frac2 = f"{fib[m - 1]}/{fib[m]}"
            x1 = a + (fib[m - 2] / fib[m]) * (b - a)
            x2 = a + (fib[m - 1] / fib[m]) * (b - a)
        else:
            frac1 = "1/2 (+delta)"
            frac2 = "1/2 (+delta)"
            x1 = a + 0.5 * (b - a)
            x2 = x1 + delta

        f1 = fc.eval(x1)
        f2 = fc.eval(x2)
        lk = b - a

        if f1 <= f2:
            b = x2
            decision = f"f1 <= f2 -> b={b:.4f}"
        else:
            a = x1
            decision = f"f1 > f2 -> a={a:.4f}"

        rows.append((k, m, frac1, frac2, a, b, x1, x2, f1, f2, lk, decision))

    nf = fc.count
    l_final = b - a
    l_bound = l0 / fib[n_val]
    x_star = 0.5 * (a + b)
    f_star = fc.eval(x_star)
    return x_star, f_star, rows, nf, n_val, l_final, l_bound, search_rows


def golden_section_compare(fc: FunctionCounter, a0: float, b0: float, eps: float = 1e-3):
    
    fc.reset()
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    one_minus_tau = 1.0 - tau
    a, b = a0, b0
    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = fc.eval(x1)
    f2 = fc.eval(x2)

    while (b - a) > eps:
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = a + one_minus_tau * (b - a)
            f1 = fc.eval(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = fc.eval(x2)

    return 0.5 * (a + b), b - a, fc.count


def main():
    x0 = 1.95
    delta0 = 0.2
    eps = 1e-3

    fc = FunctionCounter()
    a0, b0, svenn_nf = svenn_interval(fc, x0=x0, delta0=delta0)
    l0 = b0 - a0
    r_req = l0 / eps

    print(f"Свенн : [a0, b0] = [{a0:.4f}, {b0:.4f}], L0 = {l0:.4f}, Nf = {svenn_nf}")
    print(f"Требуемое сжатие R = L0 / eps = {r_req:.2f} при eps = {eps}\n")

    x_fib, f_fib, fib_rows, fib_nf, n_val, l_final, l_bound, search_rows = fibonacci_method(
        fc, a0, b0, eps=eps
    )

    print("=== ТАБЛИЦА ПОИСКА N ===")
    for idx, f_num, ok in search_rows:
        mark = "ТАК" if ok else "ні"
        print(f"N={idx:2d} | F_N={f_num:4d} | F_N >= {r_req:.1f}? {mark:3s} | L0/F_N={l0 / f_num:.6f}")
    print(f"Выбрано N = {n_val} (F_{n_val} = {search_rows[n_val - 1][1]})\n")

    print("=== МЕТОД ЧИСЕЛ ФИБОНАЧЧИ ===")
    for k, m, fr1, fr2, ak, bk, x1, x2, f1, f2, lk, dec in fib_rows:
        print(
            f"k={k} m={m} ({fr1}/{fr2}) | [{ak:.4f}, {bk:.4f}] | "
            f"x1={x1:.4f} x2={x2:.4f} | f1={f1:.5f} f2={f2:.5f} | L={lk:.5f} | {dec}"
        )

    print(
        f"\nx* = {x_fib:.5f}, f(x*) = {f_fib:.5f}, Nf (поиск) = {fib_nf}, "
        f"L_final = {l_final:.6f}, L0/F_N = {l_bound:.6f}, гарантия L_final <= L0/F_N: {l_final <= l_bound}\n"
    )

    x_gs, l_gs, gs_nf = golden_section_compare(fc, a0, b0, eps=eps)
    print("=== СРАВНЕНИЕ С ЗОЛОТЫМ СЕЧЕНИЕМ (ЛР 3) ===")
    print(f"Фибоначчи:       x*={x_fib:.5f}, L_final={l_final:.6f}, Nf={fib_nf}")
    print(f"Золотое сечение: x*={x_gs:.5f}, L_final={l_gs:.6f}, Nf={gs_nf}")


if __name__ == "__main__":
    main()