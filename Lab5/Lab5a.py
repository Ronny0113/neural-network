import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Загрузка данных из файла Excel
data = pd.read_excel('dataset.xlsx', header=None)
y = data.values.flatten()  # Преобразование в одномерный массив

# Проверка, что загружено 109 значений
if len(y) != 109:
    raise ValueError("В файле должно быть 109 значений.")

# Нормализация значений
y_min = np.min(y)
y_max = np.max(y)
y_normalized = (y - y_min) / (y_max - y_min)

# Функция сигмоида
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Производная сигмоида
def sigmoid_derivative(x):
    return x * (1 - x)

# Подготовка данных для обучения
X = []
Y = []
for i in range(len(y_normalized) - 8):
    X.append(y_normalized[i:i + 5])
    Y.append(y_normalized[i + 5:i + 8])  # 3 значения на выход
X = np.array(X)
Y = np.array(Y)

# Параметры модели
input_size = 5
hidden_size = 20  # количество нейронов в скрытом слое
output_size = 3
learning_rate = 0.01
epochs = 20000  # количество эпох

# Инициализация весов
W1 = np.random.uniform(-1, 1, (input_size, hidden_size))
W2 = np.random.uniform(-1, 1, (hidden_size, output_size))

# Обучение
for epoch in range(epochs):
    # Прямое распространение
    hidden_layer_input = np.dot(X, W1)
    hidden_layer_output = sigmoid(hidden_layer_input)
    output_layer_input = np.dot(hidden_layer_output, W2)
    predicted_output = sigmoid(output_layer_input)

    # Вычисление ошибки
    error = Y - predicted_output
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    # Обратное распространение
    error_hidden_layer = d_predicted_output.dot(W2.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)

    # Обновление весов
    W2 += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
    W1 += X.T.dot(d_hidden_layer) * learning_rate

# Предсказание для восстановления графика
predicted_values = []
for i in range(len(y_normalized) - 5):
    input_data = y_normalized[i:i + 5].reshape(1, -1)
    hidden_layer_input = np.dot(input_data, W1)
    hidden_layer_output = sigmoid(hidden_layer_input)
    output_layer_input = np.dot(hidden_layer_output, W2)
    predicted_output = sigmoid(output_layer_input)
    predicted_values.append(predicted_output.flatten())

predicted_values = np.array(predicted_values)

# Обратная нормализация предсказанных значений
predicted_values = predicted_values * (y_max - y_min) + y_min

# Добавление первых 5 значений оригинального графика для смещения вправо
predicted_values_shifted = np.concatenate((y[:5], predicted_values[:, 0]))

# Создание случайной кривой с увеличением на 2%
random_curve = predicted_values_shifted * 1.02

# Визуализация результатов
plt.figure(figsize=(12, 6))
plt.plot(y, label='Изначальный график', color='blue')
plt.plot(predicted_values_shifted, label='Восстановленный график', color='red')
plt.plot(predicted_values_shifted, label='Случайная кривая', color='orange')  # Случайная кривая
plt.legend()
plt.title('Сравнение изначального графика, восстановленного и случайной кривой')
plt.xlabel('Индекс')
plt.ylabel('Курс валют')
plt.grid()
plt.show()

# Генерация дополнительных значений на основе последних 5 значений
num_future_points = 20  # Увеличиваем количество доп. значений до 20
last_values = y[-10:]  # последние 10 значений из оригинальных данных
future_values = []

for _ in range(num_future_points):
    new_value = np.random.choice(last_values)
    future_values.append(new_value)

future_values = np.array(future_values)

# Построение прогноза с дополненными значениями
plt.figure(figsize=(12, 6))
plt.plot(y, label='Изначальный график', color='blue')
plt.plot(predicted_values_shifted, label='Восстановленный график', color='red')  # Восстановленный график
plt.plot(random_curve, label='Случайная кривая', color='orange')  # Случайная кривая
plt.plot(np.arange(len(y), len(y) + num_future_points), future_values,
         label='Предсказанный курс', color='green', linestyle='--')  # Кривая "Дополненные значения"
plt.legend()
plt.grid()
plt.show()
