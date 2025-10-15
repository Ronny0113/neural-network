import torch
from random import randint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return (1 / (1 + torch.exp(-x)))

def sigmoid_derivative(x):
    return (torch.exp(-x) / ((1 + torch.exp(-x))**2))

def go_forward(x_inp, w):
    z = torch.mv(w[:, :5], x_inp) + w[:, 5]  # Вычисление входов нейронов
    y = sigmoid(z)  # Применение сигмоидной функции активации
    return y, z

def load_data(filename):
    df = pd.read_excel(filename)
    data = df.iloc[:, 0].values
    min_d = min(data)
    data = data - min_d  # Нормализация
    max_d = max(data)
    data = data/max_d
    return data, min_d, max_d


def create_dataset(data, input_size=5, output_size=3):
    X, Y = [], []
    for i in range(len(data) - input_size - output_size):
        X.append(data[i:i+input_size])
        Y.append(data[i+input_size:i+input_size+output_size])
    X = np.array(X)
    Y = np.array(Y)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)

torch.manual_seed(23)
# Матрица весов размером (3, 6) - 3 выходных нейрона, 5 входных + 1 смещение
W = torch.rand(18).view(3, 6) - 0.5

data, min_d, max_d = load_data('dataset.xlsx')
x_train, y_train = create_dataset(data)

lmd = 0.01  # Шаг обучения
N_batches = 5  # Количество мини-батчей
N_iter_per_batch = 100  # Итераций на батч
total = len(y_train)  # Размер обучающей выборки
batch_size = total // N_batches  # Размер одного мини-батча

# Перемешивание данных и разбиение на мини-батчи
# indices = np.random.permutation(total)
# x_train_shuffled = x_train[indices]
# y_train_shuffled = y_train[indices]
x_train_shuffled = x_train
y_train_shuffled = y_train
mini_batches = [
    (x_train_shuffled[i * batch_size:(i + 1) * batch_size],
     y_train_shuffled[i * batch_size:(i + 1) * batch_size])
    for i in range(N_batches)
]


for _ in range(100):
    for x_batch, y_batch in mini_batches:
        for _ in range(N_iter_per_batch):
            k = randint(0, batch_size - 1)
            x = x_batch[k]  # Случайный выбор образа из батча
            y, z = go_forward(x, W)  # Прямой проход по сети
            e = y - y_batch[k]  # Ошибка
            delta = e * sigmoid_derivative(z)  # Локальный градиент

            # Корректировка весов и bias
            W[:, :5] -= lmd * delta.view(3, 1) * x
            W[:, 5] -= lmd * delta

# Тестирование обученной сети
for x, d in zip(x_train, y_train):
    y, _ = go_forward(x, W)
    print(f"Выходное значение НС: {y.tolist()} => {d.tolist()}")

# Результирующие весовые коэффициенты
print(W)

def predict(predicted, iters):
    for _ in range(iters):
        x = torch.tensor(predicted[-5:], dtype=torch.float32)
        y, _ = go_forward(x, W)
        predicted.extend(y.tolist())
    return np.array(predicted) * max_d + min_d

restored = predict(x_train[0].tolist(), len(x_train)//3)
predicted = predict(x_train[-1].tolist(), len(x_train)//3)
random_pred = predict([0.6, 0.61, 0.63, 0.65, 0.7], len(x_train)//3)

# Графики
plt.figure(figsize=(12, 6))
plt.plot((x_train[:, 0] * max_d + min_d), label='Исходный курс')
plt.plot(restored, label='Восстановленный курс')
plt.plot(random_pred, label='Случайный курс')
plt.plot(range(len(x_train), len(x_train) + len(x_train) + 4), predicted, label='Предсказанный курс')
plt.legend()
plt.show()
