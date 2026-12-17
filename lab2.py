import numpy as np
import matplotlib.pyplot as plt

A = np.array([
    [-2.5, 1, 1],
    [1, -3, 0.5],
    [0.5, 1, -2]
])

def f(t, y):
    return A @ y

h = 0.01
t = np.linspace(0, 5, 501)
Y = np.zeros((len(t), 3))
Y[0] = [0.1, 0.2, 0.3]

# Метод Рунге-Кутти четвертого порядку
for i in range(len(t) - 1):
    k1 = f(t[i], Y[i])
    k2 = f(t[i] + h/2, Y[i] + h*k1/2)
    k3 = f(t[i] + h/2, Y[i] + h*k2/2)
    k4 = f(t[i] + h, Y[i] + h*k3)
    Y[i+1] = Y[i] + h/6 * (k1 + 2*k2 + 2*k3 + k4)

# Точний розв'язок методом власних значень
eigenvalues, V = np.linalg.eig(A)
C = np.linalg.solve(V, Y[0])
exact = np.array([V @ (C * np.exp(eigenvalues * x)) for x in t]).real
print("Власні значення:", eigenvalues)
print("Максимальна абсолютна похибка:", np.max(np.abs(Y - exact)))

for j in range(3):
    plt.plot(t, Y[:, j], label=f"y{j+1}(t)")

plt.xlabel("Час t")
plt.ylabel("Значення y")
plt.title("Розв'язок системи диференціальних рівнянь")
plt.legend()
plt.grid()
plt.show()
