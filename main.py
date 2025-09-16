import numpy as np
import matplotlib.pyplot as plt


def function(x):
    return x + 1


def calculate_method_rectangles(left_bord, right_bord, step, func):
    a = left_bord
    b = left_bord + step
    result = 0.0

    while a < right_bord:
        if b > right_bord:
            b = right_bord

        middle = (a + b) / 2
        h_step = (b - a)

        result += func(middle) * h_step

        a = b
        b += step

    return result


def calculate_a_0(res_integrate):
    a_0 = (1 / np.pi) * res_integrate
    return a_0


def calculate_a_k(k, left_border, right_border, step, func):
    def integrand_func(x):
        return func(x) * np.cos(k * x)

    integral = calculate_method_rectangles(left_border, right_border, step, integrand_func)
    a_k = (1 / np.pi) * integral
    return a_k


def calculate_b_k(k, left_border, right_border, step, func):
    def integrand_func(x):
        return func(x) * np.sin(k * x)

    integral = calculate_method_rectangles(left_border, right_border, step, integrand_func)
    b_k = (1 / np.pi) * integral
    return b_k


def calculate_fourier_coefficients(n_terms, left_border, right_border, step, func):
    a_coeffs = []
    b_coeffs = []

    integral_0 = calculate_method_rectangles(left_border, right_border, step, func)
    a_0 = calculate_a_0(integral_0)

    for k in range(1, n_terms + 1):
        a_k = calculate_a_k(k, left_border, right_border, step, func)
        b_k = calculate_b_k(k, left_border, right_border, step, func)

        a_coeffs.append(a_k)
        b_coeffs.append(b_k)

    return a_0, a_coeffs, b_coeffs


def calculate_frequency(period):
    return (2 * np.pi) / period


def calculate_phase(a, b):
    return np.arctan2(a, b)


def calculate_A_n(a, b):
    return np.sqrt(a ** 2 + b ** 2)


def reconstruct_signal(t, a_0, A_n, phases, n_terms):

    result = a_0 / 2 * np.ones_like(t)
    omega = 1

    for n in range(1, n_terms + 1):
        result += A_n[n - 1] * np.sin(n * omega * t + phases[n - 1])

    return result


def reconstruct_signal_without_phases(t, a_0, A_n, n_terms):
    result = a_0 / 2 * np.ones_like(t)
    omega = 1

    for n in range(1, n_terms + 1):
        result += A_n[n - 1] * np.sin(n * omega * t)

    return result


if __name__ == "__main__":

    left_border = -np.pi
    right_border = np.pi
    step = 1 * 10 ** -4
    n_terms = 10
    n_periods = 1
    t = np.linspace(-n_periods * np.pi, n_periods * np.pi, 1000)

    a_0, a_coeffs, b_coeffs = calculate_fourier_coefficients(n_terms, left_border, right_border, step, function)

    A_n = [calculate_A_n(a, b) for a, b in zip(a_coeffs, b_coeffs)]
    phases = [calculate_phase(a, b) for a, b in zip(a_coeffs, b_coeffs)]

    print("Результаты расчета:")
    print(f"a₀ = {a_0:.4f}")
    for n in range(n_terms):
        print(f"n={n + 1}: a_{n + 1}={a_coeffs[n]:.4f}, b_{n + 1}={b_coeffs[n]:.4f}, "
              f"A_{n + 1}={A_n[n]:.4f}, φ_{n + 1}={phases[n]:.4f} рад")

    original_signal = function(t)
    reconstructed_signal = reconstruct_signal(t, a_0, A_n, phases, n_terms)
    reconstructed_no_phases = reconstruct_signal_without_phases(t, a_0, A_n, n_terms)

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.plot(t, original_signal, 'b-', linewidth=2, label='Исходный сигнал f(t)')
    plt.plot(t, reconstructed_signal, 'r--', linewidth=2, label='Ряд Фурье (с фазами)')
    plt.plot(t, reconstructed_no_phases, 'g:', linewidth=2, label='Ряд Фурье (без фаз, φₙ=0)')
    plt.xlabel('Время')
    plt.ylabel('Амплитуда')
    plt.title('Сравнение исходного сигнала и аппроксимаций Фурье')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 3)
    n_values = range(1, n_terms + 1)
    plt.stem(n_values, A_n)
    plt.xlabel('Номер гармоники (n)')
    plt.ylabel('Амплитуда Aₙ')
    plt.title('Амплитудный спектр')
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.stem(n_values, phases)
    plt.xlabel('Номер гармоники (n)')
    plt.ylabel('Фаза φₙ (рад)')
    plt.title('Фазовый спектр')
    plt.grid(True)

    plt.tight_layout()
    plt.show()