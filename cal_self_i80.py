# -*- coding: utf-8 -*-
"""MyProblem.py"""
import numpy as np
import geatpy as ea
# from sklearn.metrics import mean_squared_error
# import matplotlib.pyplot as plt


class MyProblem(ea.Problem):  # 继承Problem父类
    def __init__(self, cal_data, step_num, s_fra, v_fra, acc_fra):
        name = 'MyProblem'  # 初始化name（函数名称，可以随意设置）
        M = 1  # 初始化M（目标维数）
        maxormins = [1]  # 初始化maxormins（目标最小最大化标记列表，1：最小化该目标；-1：最大化该目标）

        self.data = cal_data

        self.s_fra = s_fra
        self.v_fra = v_fra
        self.acc_fra = acc_fra

        self.step_t = step_num / 10

        Dim = 11  # 初始化Dim（决策变量维数）
        varTypes = [0] * Dim  # 初始化varTypes（决策变量的类型，元素为0表示对应的变量是连续的；1表示是离散的）

        # a_max, kv, ks, bf_max, reaction_time, b_l, l1, l2, s0, l3, l4
        lb = [0, 0,   0,   1, 0, 1, 1,  0, 0, 0, 0]  # 决策变量下界
        ub = [8, 0.5, 0.5, 8, 3, 8, 20, 3, 3, 3, 3]  # 决策变量上界
        lbin = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 决策变量下边界（0表示不包含该变量的下边界，1表示包含）
        ubin = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 决策变量上边界（0表示不包含该变量的上边界，1表示包含）

        self.v_0 = False

        # 调用父类构造方法完成实例化
        ea.Problem.__init__(self, name, M, maxormins, Dim, varTypes, lb, ub, lbin, ubin)

    def evalVars(self, Vars):
        sim_y = []
        sim_v = []
        sim_acc = []

        now_v = round(self.data.loc[0, 'simulation_v'], 4)
        now_y = round(self.data.loc[0, 'simulation_y'], 4)

        for data_index, data_row in self.data.loc[1:, :].iterrows():
            leader_v = round(self.data.loc[data_index - 1, 'leader_v_Vel'], 4)
            leader_y = round(self.data.loc[data_index - 1, 'leader_Local_Y'], 4)
            leader_length = round(self.data.loc[data_index - 1, 'leader_v_Length'], 4)

            # b_m = np.power(now_v, 2) / (2 * Vars[:, 4]) + now_v * Vars[:, 5] + leader_length - np.power(leader_v, 2) / (2 * Vars[:, 4])
            # headway = leader_y - now_y
            b_m = np.power(now_v, 2) / (2 * Vars[:, 3]) + now_v * Vars[:, 4] + Vars[:, 8] - np.power(leader_v, 2) / (2 * Vars[:, 5])
            headway = leader_y - now_y - leader_length

            dv = leader_v - now_v
            ds = headway - b_m

            v_e = leader_v + ds / Vars[:, 6] + Vars[:, 7] * dv
            s_e = b_m + Vars[:, 9] * ds - Vars[:, 10] * dv

            a_v = 0.5 * (2 / (1 + np.exp(-1 * (now_v - v_e))) + 2 / (1 + np.exp(-1 * (headway - s_e)))) * (v_e - now_v)
            a_s = 0.5 * (2 / (1 + np.exp(-1 * (s_e - headway))) + 2 / (1 + np.exp(-1 * (v_e - now_v)))) * (headway - s_e)

            out_a = Vars[:, 0] * 0.5 * (np.tanh(Vars[:, 1] * a_v) + np.tanh(Vars[:, 2] * a_s))

            v_next = now_v + out_a * self.step_t
            v_next = np.where(v_next > 0, v_next, 0)
            y_next = now_y + v_next * self.step_t
            # y_next = now_y + (now_v + v_next) * 0.5 * self.step_t

            now_v = v_next
            now_y = y_next

            sim_y.append(y_next.reshape(-1, 1))
            sim_v.append(v_next.reshape(-1, 1))
            sim_acc.append(out_a.reshape(-1, 1))

        sim_y = np.concatenate(sim_y, axis=1)
        sim_v = np.concatenate(sim_v, axis=1)
        sim_acc = np.concatenate(sim_acc, axis=1)

        s_rmse = np.sqrt(np.mean(np.power(sim_y - np.array(self.data.loc[1:, ['LocalY']]).reshape(1, -1), 2), axis=1)).reshape(-1, 1)
        # v_rmse = np.sqrt(np.mean(np.power(sim_v - np.array(self.data.loc[1:, ['Mean Speed']]).reshape(1, -1), 2), axis=1)).reshape(-1, 1)
        # acc_rmse = np.sqrt(np.mean(np.power(sim_acc - np.array(self.data.loc[1:, ['Mean Acceleration']]).reshape(1, -1), 2), axis=1)).reshape(-1, 1)
        # print('s_rmse', s_rmse, 'v_rmse', v_rmse, 'acc_rmse', acc_rmse)
        # print('s_rmse', s_rmse/self.s_fra, 'v_rmse', v_rmse/self.v_fra, 'acc_rmse', acc_rmse/self.acc_fra)
        # n_rmse = 50*s_rmse/self.s_fra + 10*v_rmse/self.v_fra + acc_rmse/self.acc_fra
        n_rmse = s_rmse
        return n_rmse
