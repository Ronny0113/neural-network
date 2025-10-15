import openpyxl
import matplotlib.pyplot as plt
import numpy as np

def f(x): return 1

def g(x): return x

def h(x): return x**2

def p(x): return np.math.sin((6.28/130)*x)

def r(x): return 1/(x - 130)

def read_xlsx_to_array(file_path):
    workbook = openpyxl.load_workbook(file_path, data_only=True)
    sheet = workbook.active
    return [row[0] for row in sheet.iter_rows(values_only=True) if row[0] is not None]

def calc_coeffs(data):
    n = len(data)
    t_values = np.arange(1, n + 1)
    
    funcs = [f, g, h, p, r]
    func_values = np.array([[func(t) for t in t_values] for func in funcs])
    
    x_vals = np.dot(func_values, data) / n
    A = np.dot(func_values, func_values.T) / n
    
    return np.linalg.solve(A, x_vals)

def plot_graph(data_array, coeffs):
    t_values = np.arange(1, len(data_array) + 1)
    funcs = [f, g, h, p, r]
    
    components = [coeff * np.array([func(t) for t in t_values]) for coeff, func in zip(coeffs, funcs)]
    func_values = sum(components)
    
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    
    axs[0].plot(t_values, data_array, label='Исходные данные', linestyle='-')
    axs[0].plot(t_values, func_values, label='Линия регрессии', linestyle='--')
    axs[0].set_title('1 Молдавский Лей к Украинской Гривне')
    axs[0].set_xlabel('t')
    axs[0].set_ylabel('Значения')
    axs[0].grid()
    axs[0].legend()
    
    axs[1].plot(t_values, data_array, label='Исходные данные', linestyle='-')
    labels = ['1', 'x', 'x^2', 'sin((6.28/130)*x)', '1/(x - 130)']
    for component, label in zip(components, labels):
        if label == '1':
            axs[1].plot(t_values, component, label=label, linestyle='--')
        else:
            axs[1].plot(t_values, components[0]+component, label=label, linestyle='--')
    
    axs[1].set_title('Компоненты регрессии')
    axs[1].set_xlabel('t')
    axs[1].set_ylabel('Значения')
    axs[1].grid()
    axs[1].legend()
    
    plt.tight_layout()
    plt.show()

file_path = "dataset.xlsx"
data_array = read_xlsx_to_array(file_path)

coeffs = calc_coeffs(data_array)
print(*coeffs)

plot_graph(data_array, coeffs)
