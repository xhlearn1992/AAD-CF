import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
# plt.rcParams['font.family'] = 'SimHei'


# ========== 1. 定义 DVH 跟驰模型 (示例形式, 你可替换为你的公式) ==========
def dvh_acceleration(v, s, delta_v, v0=15, T=1.5, a=1.0, b=1.5, s0=2.0):
    """
    DVH模型加速度函数 (示例: 可换为你的真实模型公式)
    v: 当前车速
    s: 当前车间距
    delta_v: 与前车速度差 (v - v_lead)
    v0: 期望速度
    T: 安全时距
    a: 最大加速度
    b: 舒适减速度
    s0: 最小间距
    """
    s_star = s0 + v * T + v * delta_v / (2*np.sqrt(a*b))
    acc = a * (1 - (v/v0)**2 - (s_star/s)**2)
    return acc

a_max = 3
leader_length = 5
b_f = 3
b_l = 5
reaction_time = 1.0
s_0 = 1.0

k_v = 0.1
k_s = 0.1

l_1 = 4
l_2 = 1

l_3 = 1
l_4 = 1
def aadcf(v_f, v_l, s_h):
    # s_m = np.power(v_f, 2) / (2 * b_f) + v_f * reaction_time + s_0 + leader_length - np.power(v_l, 2) / (2 * b_f)
    # headway = s_h

    s_m = np.power(v_f, 2) / (2 * b_f) + v_f * reaction_time + s_0 - np.power(v_l, 2) / (2 * b_l)
    headway = s_h - leader_length

    dv = v_l - v_f
    ds = headway - s_m

    v_e = v_l + ds / l_1 + l_2 * dv
    s_e = s_m - l_3 * dv + l_4 * ds
    s_a = 2
    a_v = 0.5*(s_a/(1+np.exp(-1*(v_f - v_e))) + s_a/(1+np.exp(-1*(headway - s_e)))) * (v_e - v_f)
    a_s = 0.5*(s_a/(1+np.exp(-1*(s_e - headway))) + s_a/(1+np.exp(-1*(v_e - v_f)))) * (headway - s_e)

    out_a = a_max * 0.5 * (np.tanh(k_v * a_v) + np.tanh(k_s * a_s))
    return out_a

# ========== 2. 仿真参数 ==========
N = 15           # 车辆数
t_max = 60       # 仿真时间 (s)
dt = 0.1         # 时间步长
steps = int(t_max/dt)

# 初始状态 (全部静止, 车距=5m)
x = np.zeros((steps, N))  # 位置
v = np.zeros((steps, N))  # 速度

# 初始车队排布 (车头向正方向, 每辆车间距 5m)
ini_d = leader_length + 1.0
for i in range(N):
    x[0, i] = -i * ini_d

# ========== 3. 仿真迭代 ==========
for t in range(steps-1):
    # if t<50:
    #     continue
    for i in range(N):
        if i == 0:
            # 第一辆车匀加速启动 (模拟绿灯起步)
            acc = 3.0 if v[t, i] < 15 else 0
        # elif i == 14:
        #     v_15 = v[t, i]
        #     if v_15 != 0:
        #         print('t', t)
        else:
            s = x[t, i-1] - x[t, i] - leader_length  # 有效间距
            delta_v = v[t, i] - v[t, i-1]
            acc = aadcf(v[t, i], v[t, i-1], s)
            # acc = dvh_acceleration(v[t, i], s, delta_v)

        # 更新速度和位置
        v[t+1, i] = max(0, v[t, i] + acc*dt)
        x[t+1, i] = x[t, i] + v[t+1, i]*dt


# ========== 4. 画启动波时空图 ==========
# 画图
# 画
rcParams['font.family'] = 'Arial'
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16


plt.figure(figsize=(8,6))
for i in range(N):
    # plt.plot(np.arange(steps)*dt, x[:, i], label=f'Car {i+1}' if i<3 else "")
    plt.plot(np.arange(steps)*dt, x[:, i], label=f'Car {i+1}')

plt.xlabel(r'$Time (s)$', fontsize=15)
plt.ylabel(r'$Position (m)$', fontsize=15)
plt.title("Simulation trajectory of starting waves")
plt.grid(True)
plt.legend()
plt.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.1)
plt.savefig('qidong_trajectory.jpg', dpi=300)
plt.show()


# ========== 5. 画启动波的时空图像 (横轴时间, 纵轴车号, 颜色=速度) ==========
plt.figure(figsize=(8,6))
plt.imshow(v.T, aspect='auto', origin='lower',
           extent=[0, t_max, 1, N], cmap='jet')
plt.colorbar(label="velocity (m/s)")

plt.xlabel(r'$Time (s)$', fontsize=15)
plt.ylabel('Number of cars', fontsize=15)
plt.title("Simulated time-space diagram of starting waves")
plt.grid(True)
plt.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.1)
plt.savefig('qidong_timespace.jpg', dpi=300)
plt.show()