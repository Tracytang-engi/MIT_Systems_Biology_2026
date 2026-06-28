import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# -------------------------
# 1. Parameters
# -------------------------
k1p = 1.0      # k_{1+}
k1m = 0.1      # k_{1-}
k2 = 0.001

# initial concentrations
E0 = 0.01
S0 = 1.0
ES0 = 0.0
P0 = 0.0

y0 = [E0, S0, ES0, P0]


# -------------------------
# 2. Define ODE system
# -------------------------
def enzyme_ode(t, y):#定义这个微分方程
    E, S, ES, P = y

    binding = k1p * E * S
    unbinding = k1m * ES
    product_formation = k2 * ES

    dE_dt = -binding + unbinding + product_formation
    dS_dt = -binding + unbinding
    dES_dt = binding - unbinding - product_formation
    dP_dt = product_formation

    return [dE_dt, dS_dt, dES_dt, dP_dt]#定义微分方程所有量的表达式


# -------------------------
# 3a. Short-time simulation: t = 0 to 5
# -------------------------
t_short = np.linspace(0, 5, 1000)
#想要求的用来画图的数据点是0-5这个区间分成1000份
sol_short = solve_ivp(
    enzyme_ode,#当前变量变化速度是多少
    t_span=(0, 5),#积分区间
    y0=y0,#初始条件
    t_eval=t_short#计算在这些时间点的答案，而不是积分步长（系统自己决定）
)

E_short, S_short, ES_short, P_short = sol_short.y
#SciPY数值积分语法：ivp是初值问题。
plt.figure()
plt.plot(t_short, E_short, label='[E]')
plt.plot(t_short, S_short, label='[S]')
plt.plot(t_short, ES_short, label='[ES]')
plt.plot(t_short, P_short, label='[P]')
plt.xlabel('Time')
plt.ylabel('Concentration')
plt.title('Short-time behaviour: t = 0 to 5')
plt.legend()
plt.grid(True)
plt.show()


# -------------------------
# 3b. Long-time simulation: t = 0 to 100000
# -------------------------
t_long = np.linspace(0, 100000, 3000)

sol_long = solve_ivp(
    enzyme_ode,
    t_span=(0, 100000),
    y0=y0,
    t_eval=t_long
)

E_long, S_long, ES_long, P_long = sol_long.y

plt.figure()
plt.plot(t_long, E_long, label='[E]')
plt.plot(t_long, S_long, label='[S]')
plt.plot(t_long, ES_long, label='[ES]')
plt.plot(t_long, P_long, label='[P]')
plt.xlabel('Time')
plt.ylabel('Concentration')
plt.title('Long-time behaviour: t = 0 to 100000')
plt.legend()
plt.grid(True)
plt.show()


# -------------------------
# 3c. Rate of production of P vs [S]
# -------------------------
rate_P = k2 * ES_long

plt.figure()
plt.plot(S_long, rate_P)
plt.xlabel('[S]')
plt.ylabel('d[P]/dt')
plt.title('Rate of product formation vs substrate concentration')
plt.grid(True)
plt.show()


# -------------------------
# 4. Michaelis-Menten comparison
# -------------------------
Etot = E0 + ES0

Vmax = k2 * Etot
Km = (k1m + k2) / k1p

S_values = np.linspace(0.001, 1.0, 500)
V_MM = Vmax * S_values / (Km + S_values)#这些就是MM的定义！最大速度，Km常数等都是定义。

plt.figure()
plt.plot(S_long, rate_P, label='Simulation')
plt.plot(S_values, V_MM, '--', label='Michaelis-Menten')
plt.xlabel('[S]')
plt.ylabel('d[P]/dt')
plt.title('Simulation vs Michaelis-Menten')
plt.legend()
plt.grid(True)
plt.show()

print("Vmax =", Vmax)
print("Km =", Km)