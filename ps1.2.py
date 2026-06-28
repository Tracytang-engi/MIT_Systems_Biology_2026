import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Data: V = reaction rate, S = substrate concentration
V = np.array([0.15, 0.34, 0.35, 0.42, 0.48,
              0.60, 0.52, 0.63, 0.63, 0.63,
              0.60, 0.66, 0.69, 0.63, 0.73,
              0.69, 0.74, 0.77, 0.72, 0.75])

S = np.array([0.10, 0.15, 0.19, 0.24, 0.29,
              0.34, 0.38, 0.43, 0.48, 0.53,
              0.57, 0.62, 0.67, 0.72, 0.76,
              0.81, 0.86, 0.91, 0.95, 1.00])

# Michaelis-Menten model
def michaelis_menten(S, Vmax, Km):#注意这里的语法：Vmax和Km是待拟合，
    return Vmax * S / (Km + S)

# (b) Nonlinear fit
params, cov = curve_fit(michaelis_menten, S, V, p0=[1.0, 0.2])#cov是covariance matrix。评估参数是否可靠。
#Vmax 的估计误差有多大，Km 的估计误差有多大， 两者之间是否相关
#p0是初始猜测值，这个函数是Scipy里面的（要拟合的函数，自变量，实验数据，初始猜测），params是一个list，里面是对应的的fit的两个参数。
Vmax_fit, Km_fit = params
#将得到的最优参数存在params里面。这里是list unpacking

# Smooth curve for plotting
S_smooth = np.linspace(min(S), max(S), 300)#为了增加更多的数据点，还是用的拟合好的模型（参数已经确定）
V_fit = michaelis_menten(S_smooth, Vmax_fit, Km_fit)

plt.figure()
plt.scatter(S, V, label="data")
plt.plot(S_smooth, V_fit, label="Michaelis-Menten fit")
plt.xlabel("S")
plt.ylabel("V")
plt.title("Michaelis-Menten Fit")
plt.legend()
plt.show()

print("Nonlinear Michaelis-Menten fit:")
print(f"Vmax = {Vmax_fit:.4f}")
print(f"Km   = {Km_fit:.4f}")

# (c) Lineweaver-Burk fit
x = 1 / S
y = 1 / V

slope, intercept = np.polyfit(x, y, 1)

Vmax_LB = 1 / intercept
Km_LB = slope / intercept

y_fit = slope * x + intercept

plt.figure()
plt.scatter(x, y, label="reciprocal data")
plt.plot(x, y_fit, label="Lineweaver-Burk fit")
plt.xlabel("1/S")
plt.ylabel("1/V")
plt.title("Lineweaver-Burk Plot")
plt.legend()
plt.show()

print("\nLineweaver-Burk fit:")
print(f"Vmax = {Vmax_LB:.4f}")
print(f"Km   = {Km_LB:.4f}")

# (d) Comparison
print("\nComparison:")
print(f"Difference in Vmax = {Vmax_fit - Vmax_LB:.4f}")
print(f"Difference in Km   = {Km_fit - Km_LB:.4f}")