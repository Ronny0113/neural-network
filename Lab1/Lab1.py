import openpyxl
import matplotlib.pyplot as plt

def read_xlsx_to_array(file_path):              #Читает данные из XLSX-файла и возвращает первый столбец в виде списка.
    workbook = openpyxl.load_workbook(file_path)
    sheet = workbook.active
    data = []
    for row in sheet.iter_rows(values_only=True):
        data.append(row[0])
    return data

def calc_param(data):                       #Вычисляет средние значения параметров t, t^2, x и x*t.
    n = len(data)

    t_values = [t + 1 for t in range(n)]
    t_squared_values = [t**2 for t in t_values]
    x_t_values = [x * t for t, x in zip(t_values, data)]
    
    avg_t = sum(t_values) / n
    avg_t_2 = sum(t_squared_values) / n
    avg_x = sum(data) / n
    avg_x_t = sum(x_t_values) / n
    
    return (avg_t, avg_t_2, avg_x, avg_x_t)

def calc_koef(avg_t, avg_t_2, avg_x, avg_x_t):          #Вычисляет коэффициенты A и B
    a = (avg_x_t - (avg_x * avg_t))/(avg_t_2 - (avg_t * avg_t))
    b = avg_x - (a * avg_t)
    return a, b

def plot_graph(data_array, diff_data, diff2_data, a, b, a1, b1, a2, b2):        #Строит три отдельных графика
    t_values = [t + 1 for t in range(len(data_array))]
    func_values = [a * t + b for t in t_values]
    func1_values = [(a1 * ((t ** 2) / 2)) + (b1 * t) + b for t in t_values]
    func2_values = [(a2 * ((t ** 3)/6)) + (b2* ((t ** 2) / 2)) + (b1 * t) + b for t in t_values]
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))     # Создаём 3 подграфика в одном окне
    
    axs[0].plot(t_values, data_array, label='Исходные данные', linestyle='-')       # График исходных данных
    axs[0].plot(t_values, func_values, label='Линия регрессии', linestyle='--')
    axs[0].plot(t_values, func1_values, label='*Линия регрессии', linestyle='--')
    axs[0].plot(t_values, func2_values, label='**Линия регрессии', linestyle='--')
    axs[0].set_title('1 Молдавский Лей к Украинской Гривне')
    axs[0].set_xlabel('t')
    axs[0].set_ylabel('Значения')
    axs[0].grid()
    axs[0].legend()
    
    func1_values = [a1 * t + b1 for t in t_values[:len(diff_data)]]
    func2_values = [(a2 * ((t ** 2) / 2)) + (b2 * t) + b1 for t in t_values[:len(diff_data)]]

    axs[1].plot(t_values[:len(diff_data)], diff_data, label='Первая производная', linestyle='-', color='orange')    # График первой производной
    axs[1].plot(t_values[:len(diff_data)], func1_values, label='*Линия регрессии', linestyle='--')
    axs[1].plot(t_values[:len(diff_data)], func2_values, label='**Линия регрессии', linestyle='--')
    axs[1].set_title('Первая производная')
    axs[1].set_xlabel('t')
    axs[1].set_ylabel('Значения')
    axs[1].grid()
    axs[1].legend()
    
    func2_values = [a2 * t + b2 for t in t_values[:len(diff2_data)]]

    axs[2].plot(t_values[:len(diff2_data)], diff2_data, label='Вторая производная', linestyle='-', color='red')     # График второй производной
    axs[2].plot(t_values[:len(diff2_data)], func2_values, label='**Линия регрессии', linestyle='--')
    axs[2].set_title('Вторая производная')
    axs[2].set_xlabel('t')
    axs[2].set_ylabel('Значения')
    axs[2].grid()
    axs[2].legend()
    
    plt.tight_layout()
    plt.show()

def differentiate(data):       #Вычисляет производную 
    return [data[i+1] - data[i] for i in range(len(data)-1)]

file_path = "dataset.xlsx"
data_array = read_xlsx_to_array(file_path)

param = calc_param(data_array)  # Вычисляем средние значения параметров
a, b = calc_koef(param[0], param[1], param[2], param[3])    # Находим коэффициенты линейной регрессии
print("A = ",a,", B = ", b)

diff_data = differentiate(data_array)       # Вычисляем производные
param1 = calc_param(diff_data)
a1, b1 = calc_koef(param1[0], param1[1], param1[2], param1[3])
print("A* = ",a1,", B* = ", b1)

diff2_data = differentiate(diff_data)
param2 = calc_param(diff2_data)
a2, b2 = calc_koef(param2[0], param2[1], param2[2], param2[3])
print("A** = ",a2,", B** = ", b2)

plot_graph(data_array, diff_data, diff2_data, a, b, a1, b1, a2, b2)