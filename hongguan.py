import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import scipy.io as io

# 仿真实验参数
N = 140 # 车辆数
road_length = 1000
sim_time = 300
dt = 1
steps = int(sim_time / dt)
init_v = 15.0  # 初始的速度

# 初始化车辆的位置与速度
positions = np.linspace(0, road_length, N, endpoint=False)
velocities = np.ones(N)*init_v

# 保存仿真过程中所有车辆的位置和速度的矩阵
# 横轴是时间，列是车辆
positions_array = np.zeros((steps, N))
velocities_array = np.zeros((steps, N))

# aadcf模型的参数
a_max = 3
leader_length = 4.5
b_f = 4
b_l = 5
reaction_time = 1.0
s_0 = 1.0

k_v = 0.1
k_s = 0.1

l_1 = 5
l_2 = 1

l_3 = 1
l_4 = 1

def aadcf(v_f, v_l, s_h):
    # s_m = np.power(v_f, 2) / (2 * b_f) + v_f * reaction_time + s_0 + leader_length - np.power(v_l, 2) / (2 * b_f)
    # headway = s_h

    s_m = np.power(v_f, 2) / (2 * b_f) + v_f * reaction_time + s_0 - np.power(v_l, 2) / (2 * b_l)
    headway = s_h - leader_length
    print('s_h', s_h, 's_m', s_m, 'v_f', v_f, 'v_l', v_l)

    dv = v_l - v_f
    ds = headway - s_m

    v_e = v_l + ds / l_1 + l_2 * dv
    s_e = s_m - l_3 * dv + l_4 * ds
    if s_e < 0:
        print('sssss', s_e)

    s_a = 2
    a_v = 0.5*(s_a/(1+np.exp(-1*(v_f - v_e))) + s_a/(1+np.exp(-1*(headway - s_e)))) * (v_e - v_f)
    a_s = 0.5*(s_a/(1+np.exp(-1*(s_e - headway))) + s_a/(1+np.exp(-1*(v_e - v_f)))) * (headway - s_e)

    out_a = a_max * 0.5 * (np.tanh(k_v * a_v) + np.tanh(k_s * a_s))
    return out_a


v_max = 33
def idm(v_f, v_l, s_h):
    headway = s_h - leader_length

    temp_s_1 = s_0 + v_f * reaction_time - v_f * (v_l - v_f) / (2 * np.sqrt(a_max * b_f))
    temp_v = np.power(v_f / v_max, 4)
    temp_s = np.power(temp_s_1 / headway, 2)

    out_a = a_max * (1 - temp_v - temp_s)
    return out_a

# 仿真的主循环
for t in range(steps):
    if t == 30:
        velocities[N//2] -= 10
        if velocities[N//2] < 0:
            velocities[N//2] = 0
    positions_array[t] = positions
    velocities_array[t] = velocities

    new_positions = np.copy(positions)
    new_velocities = np.copy(velocities)
    for i in range(N):
        front = (i+1) % N
        # 车头间距
        s_h = positions[front] - positions[i]
        if s_h < 0:
            s_h += road_length
        # 前后车的行驶速度
        v_f = velocities[i]
        v_l = velocities[front]

        a = aadcf(v_f, v_l, s_h)
        # a = idm(v_f, v_l, s_h)

        new_velocities[i] += a
        new_velocities[i] = max(0, new_velocities[i])

        new_positions[i] += new_velocities[i] * dt
        new_positions[i] %= road_length

    positions = new_positions
    velocities = new_velocities


# 画图
# 画
rcParams['font.family'] = 'Arial'
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16

# 画一个时空图，横轴是时间，纵轴是车辆的编号，按颜色显示速度
fig, ax = plt.subplots(figsize=(8, 6))
x = np.arange(0, steps*dt, dt)
y = np.arange(N)

T, V = np.meshgrid(x, y)
Z = velocities_array.T

c = ax.pcolormesh(T, V, Z, shading='auto', cmap='viridis')
fig.colorbar(c, ax=ax, label='Velocity (m/s)')
# ax.set_xlabel('Time (s)', fontsize=12)
# ax.set_ylabel('Number of cars', fontsize=12)
plt.xlabel(r'$Time (s)$', fontsize=15)
plt.ylabel('Number of cars', fontsize=15)

# plt.title(str(N) + '-' + str(init_v))
plt.subplots_adjust(left=0.1, right=0.98, top=0.98, bottom=0.1)
plt.savefig(str(N) + '_aadcf.jpg', dpi=300)
plt.show()

# 将数据保存
data = {'positions_array': positions_array, 'velocities_array': velocities_array}
io.savemat(str(N) + '_p_v.mat', data)

# data = io.loadmat('data.mat')



