import os
import pandas as pd
import time
import geatpy as ea
from cal_self_i80 import MyProblem
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def ga_main(data, one_id, step_num, s_fra, v_fra, acc_fra):
    # 实例化问题对象
    problem = MyProblem(data, step_num, s_fra, v_fra, acc_fra)
    # 构建算法
    algorithm = ea.soea_SEGA_templet(problem, ea.Population(Encoding='RI', NIND=100),
                                     MAXGEN=100,  # 最大进化代数
                                     logTras=0)  # 表示每隔多少代记录一次日志信息，0表示不记录。
    # 求解
    res = ea.optimize(algorithm, seed=1, verbose=False, drawing=0, outputMsg=False, drawLog=True, saveFlag=False,
                      dirName='result')
    p_list = res['Vars'].tolist()[0]
    print(one_id, 'nrmse=', res['ObjV'][0][0], 'parameters', p_list)


if __name__ == '__main__':
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

    step_num = 1
    read_data = pd.read_csv('../data/follow_data/select_follow_' + str(step_num) + '.csv')
    read_data['simulation_v'] = 0
    read_data['simulation_y'] = 0
    read_data['simulation_acc'] = 0

    id_list = list(set(read_data['Vehicle_ID']))
    # 统计已有车辆的信息
    print('个数', len(id_list))
    # all_time = 0
    # all_x = 0
    # for one_id in id_list:
    #     temp_data = read_data[read_data['Vehicle_ID'] == one_id]
    #     temp_time = len(temp_data)
    #     all_time += temp_time
    #     min_x = temp_data['LocalY'].min()
    #     max_x = temp_data['LocalY'].max()
    #     temp_x = max_x - min_x
    #     all_x += temp_x
    # print('时长', all_time/len(id_list))
    # print('距离', all_x/len(id_list))
    # print('速度', read_data['Mean Speed'].mean())
    # print('加速度', read_data['Mean Acceleration'].mean())
    #
    # read_data['headway'] = read_data['leader_Local_Y'] - read_data['LocalY']
    # print('车间距', read_data['headway'].mean())

    # id_list = sorted(id_list, reverse=True)
    # print(id_list)

    # pool = multiprocessing.Pool(processes=2)
    for train_id in id_list:
        temp_data = read_data[read_data['Vehicle_ID']==train_id].copy(True).reset_index(drop=True)
        temp_data.loc[0, 'simulation_v'] = temp_data.loc[0, 'Mean Speed']
        temp_data.loc[0, 'simulation_y'] = temp_data.loc[0, 'LocalY']
        temp_data.loc[0, 'simulation_acc'] = temp_data.loc[0, 'Mean Acceleration']

        s_fra = np.sqrt(np.mean(np.power(temp_data.loc[1:, 'LocalY'], 2)))
        v_fra = np.sqrt(np.mean(np.power(temp_data.loc[1:, 'Mean Speed'], 2)))
        acc_fra = np.sqrt(np.mean(np.power(temp_data.loc[1:, 'Mean Acceleration'], 2)))
        # print('s_fra', s_fra, 'v_fra', v_fra, 'acc_fra', acc_fra)

        ga_main(temp_data, train_id, step_num, s_fra, v_fra, acc_fra)

        # pool.apply_async(ga_main, (temp_data, train_id, s_fenmu, v_fenmu, acc_fenmu, step_num, ))

    # pool.close()
    # pool.join()
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
