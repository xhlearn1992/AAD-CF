# Sensitivity analysis template for DVH model
# Requirements: pip install SALib scikit-learn pyDOE
import numpy as np
import pandas as pd
from SALib.sample import latin, morris as morris_sample, sobol_sequence
from SALib.sample import saltelli
from SALib.analyze import morris, sobol
from sklearn.ensemble import RandomForestRegressor
from pyDOE import lhs
import multiprocessing as mp
import time

# ----------------------------
# 1) 定义参数与范围（根据你的 DVH 参数调整）
# ----------------------------
problem = {
    'num_vars': 1,
    'names': ['a_max','b_f','b_l','reaction_time','s_0', 'k_v', 'k_s', 'l_1', 'l_2', 'l_3', 'l_4'],
    'bounds': [
        [10.0, 30.0],   # v0 (m/s)
        [0.5, 2.5],     # T (s)
        [0.2, 2.0],     # a (m/s^2)
        [0.5, 4.0],     # b (m/s^2) - 舒适减速度(绝对值)
        [0.5, 3.0]      # s0 (m)
    ]
}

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
    if s_e < 0:
        print('sssss', s_e)

    s_a = 2
    a_v = 0.5*(s_a/(1+np.exp(-1*(v_f - v_e))) + s_a/(1+np.exp(-1*(headway - s_e)))) * (v_e - v_f)
    a_s = 0.5*(s_a/(1+np.exp(-1*(s_e - headway))) + s_a/(1+np.exp(-1*(v_e - v_f)))) * (headway - s_e)

    out_a = a_max * 0.5 * (np.tanh(k_v * a_v) + np.tanh(k_s * a_s))
    return out_a


# ----------------------------
# 2) 把你的仿真封装成函数 simulate(params)
#    输入：params 是按 problem['names'] 顺序的列表或数组
#    输出：metrics 字典（至少包含 'collision' (0/1) 和 其他连续指标）
# ----------------------------
def simulate(params, seed=None):
    # params: [v0, T, a, b, s0]
    # 下面的实现是示例。实际请替换为你DVH模型的仿真。
    v0, T, a, b, s0 = params
    # ---- 简单示例仿真（此处替换为真实DVH仿真） ----
    # 假设：更低 T 或 更小 s0 -> 碰撞概率增高；更大 b(制动能力) -> 碰撞概率降低
    rng = np.random.RandomState(int(time.time()*1e6) % 2**32 if seed is None else seed)
    # 构造伪指标作为示例（注意：实际用真实仿真输出）
    collision_prob = max(0.0, 0.5 - 0.01*(b) + 0.02*(1.5-T) + 0.01*(10.0 - v0)/10.0 + rng.normal(0,0.05))
    collision = 1 if rng.rand() < collision_prob else 0
    min_spacing = max(0.0, s0 + (T-1.0)*v0*0.1 - 0.5*collision)
    max_decel = max(0.1, 3.0 - b*0.4 + rng.normal(0,0.1))
    return {'collision': collision, 'min_spacing': min_spacing, 'max_decel': max_decel}

# ----------------------------
# 3) Morris 屏蔽（用于筛选）
# ----------------------------
from SALib.sample.morris import sample as morris_sampling
N_morris = 10   # r = 重复次数（可调，越大越稳健）
num_levels = 8
X_morris = morris_sampling(problem, N_morris, num_levels=num_levels, optimal_trajectories=None)
# 并行跑仿真
def run_batch(X):
    out = []
    for x in X:
        res = simulate(x)
        out.append([res['collision'], res['min_spacing'], res['max_decel']])
    return np.array(out)

# run
Y_morris = run_batch(X_morris)  # shape (samples, metrics)
# 对某一目标做 Morris 分析，比如 min_spacing
morris_res = morris.analyze(problem, X_morris, Y_morris[:,1], conf_level=0.95,
                           print_to_console=False, num_levels=num_levels)
print("Morris mu_star (for min_spacing):", morris_res['mu_star'])

# ----------------------------
# 4) 基于 Morris 结果选出重要参数 (示例：选 mu_star 最大的前 3 个)
# ----------------------------
mu_star = np.array(morris_res['mu_star'])
important_idx = np.argsort(-mu_star)[:3]
important_params = [problem['names'][i] for i in important_idx]
print("Selected important params for Sobol:", important_params)

# ----------------------------
# 5) Sobol 全局灵敏度（只针对重要参数或全部参数）
#    建议样本 N >= 500 ~ 2000，计算量随参数和N增长迅速
# ----------------------------
# 使用 SALib 的 saltelli sampler
N_sobol = 1024  # 基础样本数（可根据计算预算调整）
param_indices = list(range(problem['num_vars']))
X_sobol = saltelli.sample(problem, N_sobol, calc_second_order=False)  # 采样
# 运行仿真（并行）
def worker_run(i):
    x = X_sobol[i]
    out = simulate(x, seed=i)
    # 这里以 min_spacing 为分析对象，返回标量
    return out['min_spacing']

# 并行映射
pool = mp.Pool(max(1, mp.cpu_count()-1))
Y_sobol = pool.map(worker_run, range(X_sobol.shape[0]))
pool.close()
Y_sobol = np.array(Y_sobol)

Si = sobol.analyze(problem, Y_sobol, calc_second_order=False, print_to_console=False)
print("Sobol S1:", Si['S1'])
print("Sobol ST:", Si['ST'])

# ----------------------------
# 6) 简单替代模型：用 LHS 采样 + 随机森林拟合重要性（可作为补充）
# ----------------------------
samples = 500
X_lhs = lhs(problem['num_vars'], samples)
# 把 0-1 的LHS映射到参数区间
bounds = np.array(problem['bounds'])
X_lhs_scaled = bounds[:,0] + X_lhs * (bounds[:,1]-bounds[:,0])

Y_list = []
for x in X_lhs_scaled:
    res = simulate(x)
    Y_list.append(res['min_spacing'])
Y_arr = np.array(Y_list)

rf = RandomForestRegressor(n_estimators=200)
rf.fit(X_lhs_scaled, Y_arr)
importances = rf.feature_importances_
for name, imp in zip(problem['names'], importances):
    print(f"RF importance {name}: {imp:.3f}")

# ----------------------------
# 7) 结果解释建议（伪代码外的说明）：
# - Morris 的 mu_star 高表示该参数影响显著（可视化 mu_star 用条形图）。
# - Sobol S1 表示一阶效应（单独贡献），ST 表示含交互在内的总效应。
# - 若 ST - S1 很大，说明交互效应重要（需要注意交互项）。
# - 碰撞作为二值输出，可统计在每个参数区间上碰撞概率（分箱），绘制参数 vs 碰撞概率曲线。
