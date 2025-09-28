import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
# plt.rcParams['font.family'] = 'SimHei'
# plt.rcParams['axes.unicode_minus'] = False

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
    # print('s_h', s_h, 's_m', s_m, 'v_f', v_f, 'v_l', v_l)

    dv = v_l - v_f
    ds = headway - s_m

    v_e = v_l + ds / l_1 + l_2 * dv
    s_e = s_m - l_3 * dv + l_4 * ds
    # if s_e < 0:
    #     print('sssss', s_e)

    s_a = 2
    a_v = 0.5*(s_a/(1+np.exp(-1*(v_f - v_e))) + s_a/(1+np.exp(-1*(headway - s_e)))) * (v_e - v_f)
    a_s = 0.5*(s_a/(1+np.exp(-1*(s_e - headway))) + s_a/(1+np.exp(-1*(v_e - v_f)))) * (headway - s_e)

    out_a = a_max * 0.5 * (np.tanh(k_v * a_v) + np.tanh(k_s * a_s))
    return out_a

# ========== 2. 仿真参数 ==========
N = 15           # 车辆数
t_max = 100       # 仿真时间 (s)
dt = 0.1         # 步长
steps = int(t_max/dt)

x = np.zeros((steps, N))  # 位置
v = np.zeros((steps, N))  # 速度

# 初始条件：所有车以 15 m/s 匀速行驶，间距 30 m
for i in range(N):
    x[0, i] = -i * 40.0
    v[0, i] = 15.0

collision = np.zeros((steps, N), dtype=bool)  # 碰撞记录

# ========== 3. 仿真迭代 ==========
for t in range(steps-1):
    for i in range(N):
        if i == 0:
            # 第一辆车突然急刹车 (t > 5s 时施加强减速度)
            if t*dt > 30:
                print('1t', t)
                acc = -3.0  # 急刹车
            else:
                acc = 0.0
        else:
            s = x[t, i-1] - x[t, i] - leader_length  # 有效间距 (车长=5m)
            delta_v = v[t, i] - v[t, i-1]
            acc = aadcf(v[t, i], v[t, i - 1], s)
            # acc = dvh_acceleration(v[t, i], max(s,0.1), delta_v)

            # 碰撞检测 (间距 ≤ 0)
            if s <= 0:
                collision[t, i] = True
        # 更新状态
        v[t+1, i] = max(0, v[t, i] + acc*dt)
        x[t+1, i] = x[t, i] + v[t+1, i]*dt

    if v[t, 14] - v[t - 1, 14] < 0:
        print('14t', t, v[t - 1, 14], v[t, 14], v[t, 0])

# ========== 4. 画图 ==========
time = np.arange(steps)*dt

rcParams['font.family'] = 'Arial'
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16
rcParams['axes.unicode_minus'] = False

# (1) 轨迹图
plt.figure(figsize=(8,6))
for i in range(N):
    plt.plot(time, x[:, i], label=f'Car {i+1}')
plt.xlabel(r'$Time (s)$', fontsize=15)
plt.ylabel(r'$Position (m)$', fontsize=15)
plt.title("Simulation trajectory of braking waves")
# plt.grid(True)
plt.legend()
plt.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.1)
plt.savefig('brake_trajectory.jpg', dpi=300)
plt.show()

# (2) 时空速度图
plt.figure(figsize=(8,6))
plt.imshow(v.T, aspect='auto', origin='lower',
           extent=[0, t_max, 1, N], cmap='jet')
plt.colorbar(label="velocity (m/s)")

plt.xlabel(r'$Time (s)$', fontsize=15)
plt.ylabel('Number of cars', fontsize=15)
plt.title("Simulated time-space diagram of braking waves")
# plt.grid(True)

plt.plot([30, 30], [1, 15], color='white', linewidth=2)

plt.plot([48, 48], [1, 15], color='white', linewidth=2)

plt.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.1)
plt.savefig('brake_timespace.jpg', dpi=300)
plt.show()


# # (3) 碰撞检测结果
# plt.figure(figsize=(8,4))
# for i in range(1, N):
#     crash_times = time[collision[:, i]]
#     if len(crash_times) > 0:
#         plt.scatter(crash_times, [i]*len(crash_times), color='red', marker='x')
# plt.xlabel("时间 (s)")
# plt.ylabel("车辆编号")
# plt.title("碰撞事件 (红色叉号=发生碰撞)")
# plt.grid(True)
# plt.show()
