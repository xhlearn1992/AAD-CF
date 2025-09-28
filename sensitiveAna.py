import pandas as pd
import time
import numpy as np
from SALib.sample import saltelli
# 或者使用scipy的特殊函数
from scipy.special import expit


def cal_error(all_data, p_v):
    a_max = p_v[0]
    b_f = p_v[1]
    b_l = p_v[2]
    reaction_time = p_v[3]
    s_0 = p_v[4]
    k_v = p_v[5]
    k_s = p_v[6]
    l_1 = p_v[7]
    l_2 = p_v[8]
    l_3 = p_v[9]
    l_4 = p_v[10]

    id_list = list(set(all_data['Vehicle_ID']))

    rmse_list = []
    for train_id in id_list:
        temp_data = all_data[all_data['Vehicle_ID'] == train_id].copy(True).reset_index(drop=True)

        sim_y = []
        sim_v = []
        sim_acc = []

        now_v = round(temp_data.loc[0, 'Mean Speed'], 4)
        now_y = round(temp_data.loc[0, 'LocalY'], 4)

        for data_index, data_row in temp_data.loc[1:, :].iterrows():
            leader_v = round(temp_data.loc[data_index - 1, 'leader_v_Vel'], 4)
            leader_y = round(temp_data.loc[data_index - 1, 'leader_Local_Y'], 4)
            leader_length = round(temp_data.loc[data_index - 1, 'leader_v_Length'], 4)

            b_m = np.power(now_v, 2) / (2 * b_f) + now_v * reaction_time + s_0 - np.power(leader_v, 2) / (2 * b_l)
            headway = leader_y - now_y - leader_length

            dv = leader_v - now_v
            ds = headway - b_m

            v_e = leader_v + ds / l_1 + l_2 * dv
            s_e = b_m + l_3 * ds - l_4 * dv

            a_v = 0.5 * (2 / (1 + np.exp(-1 * (now_v - v_e))) + 2 / (1 + np.exp(-1 * (headway - s_e)))) * (v_e - now_v)

            # 使用scipy的expit函数（数值稳定的sigmoid）
            term1 = 2 * expit(s_e - headway)
            term2 = 2 * expit(v_e - now_v)
            a_s = 0.5 * (term1 + term2) * (headway - s_e)

            out_a = a_max * 0.5 * (np.tanh(k_v * a_v) + np.tanh(k_s * a_s))

            v_next = now_v + out_a
            v_next = np.where(v_next > 0, v_next, 0)
            y_next = now_y + v_next

            now_v = v_next
            now_y = y_next

            sim_y.append(y_next.reshape(-1, 1))
            sim_v.append(v_next.reshape(-1, 1))
            sim_acc.append(out_a.reshape(-1, 1))

        sim_y = np.concatenate(sim_y, axis=1)
        s_rmse = np.sqrt(np.mean(np.power(sim_y - np.array(temp_data.loc[1:, ['LocalY']]).reshape(1, -1), 2), axis=1)).reshape(-1, 1)
        rmse_list.append(s_rmse)

    return np.mean(rmse_list)


if __name__ == '__main__':
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

    step_num = 1
    read_data = pd.read_csv('../data/follow_data/select_follow_' + str(step_num) + '.csv')

    problem = {
        'num_vars': 11,
        'names': ['a_max', 'b_f', 'b_l', 'reaction_time', 's_0', 'k_v', 'k_s', 'l_1', 'l_2', 'l_3', 'l_4'],
        'bounds': [
            [0.1, 8.0],  # a_max
            [1.0, 8.0],  # b_f
            [1.0, 8.0],  # b_l
            [0.5, 3.0],  # reaction_time
            [0.0, 3.0],  # s_0
            [0.0, 0.5],  # k_v
            [0.0, 0.5],  # k_s
            [0.0, 20.0],  # l_1
            [0.0, 3.0],  # l_2
            [0.0, 3.0],  # l_3
            [0.0, 3.0],  # l_4
        ]
    }

    param_values = saltelli.sample(problem, 1000)
    print('param_values.shape', param_values.shape)

    for i in range(len(param_values)):
        p_v = param_values[i]
        rmse_s = cal_error(read_data, p_v)
        print(i, 'p_v', p_v, rmse_s)

    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))



