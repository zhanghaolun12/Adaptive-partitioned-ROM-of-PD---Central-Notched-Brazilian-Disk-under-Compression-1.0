'''
**************************** 文件：iteration.py ************************
'''
import numpy as np
from scipy.sparse.linalg import spsolve, spilu, LinearOperator, cg, gmres
#import matplotlib.pyplot as plt
import sys
import time

'''
施加强制边界条件并解代数方程组
'''
# 注意: 需要用户手动修改边界条件的施加
def solve(kk, ff, bou_u, bou_d, bou_l, bou_r, bou):
    # kk：上一次迭代使用的刚度矩阵；ff：上一次迭代使用的载荷向量
    # bou_u, bou_d, bou_l, bou_r：边界条件；bou：当前增量步的位移加载
    start_time1 = time.perf_counter()
    alpha = 10**12 # 10的12次方，用于辅助处理边界条件
    
    kt = kk.tolil() # 刚度矩阵
    #ft = ff.tolil() # 载荷向量
    rows, cols = kt.shape
    ft = np.zeros(rows)
    # ----------- 处理位移边界条件：需根据实际问题进行调整 ------------
    for i in bou_u: # 处理上边界
        kt[2 * i + 1, 2 * i + 1] *= alpha  # 对边界节点的y方向位移分量施加边界条件(索引值为i的边界节点对应的y方向位移分量的索引为 2*i+1)
        ft[2 * i + 1] = -bou * kt[2 * i + 1, 2 * i + 1] # 沿着y轴方向
    for i in bou_d: # 处理下边界
        kt[2 * i + 1, 2 * i + 1] *= alpha
        ft[2 * i + 1] = bou * kt[2 * i + 1, 2 * i + 1] # 沿着y轴反方向

    #for i in bou_l:
    #    kt[2 * i, 2 * i] *= alpha
    #    ft[2 * i] = bou * kt[2 * i, 2 * i]
    #for i in bou_r:
    #    kt[2 * i, 2 * i] *= alpha
    #    ft[2 * i] = -bou * kt[2 * i, 2 * i]

    kt[2 * 5, 2 * 5] *= alpha # 第6个节点(索引值为5)对应的x方向位移分量
    ft[2 * 5] = 0
    kt[2 * 11, 2 * 11] *= alpha # 第12个节点(索引值为11)对应的x方向位移分量
    ft[2 * 11] = 0

    kt = kt.tocsr()
    #ft = ft.tocsr()
    end_time1 = time.perf_counter()

    start_time2 = time.perf_counter()
    u = spsolve(kt, ft) # 求解线性方程组

    end_time2 = time.perf_counter()

    return u, end_time1-start_time1, end_time2-start_time2 # 返回节点位移解向量


'''
控制每个增量载荷步下的迭代计算
'''
def iteration(kk, ff, bond_flag, break_bond, count, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, 
              bou_u, bou_d, bou_l, bou_r, bou, bond_mic, stiffness_upd, nondamage):
    # a：微模量系数；bou：当前增量步下的位移加载；bond_mic：单根键的微模量值
    # stiffness_upd：更新刚度矩阵时采用的单元类型
    f = open("data\\result\\iteration_time.txt", 'a')
    it_num = 0  # 迭代次数
    num = 1     # 断键数量
    # ------------ 当前加载步下，只要有新的断键出现就更新刚度矩阵并重新求解方程组，直到不再有新的断键出现 --------------
    # 迭代求解
    while num > 0:
        it_num += 1

        u, time1, time2 = solve(kk, ff, bou_u, bou_d, bou_l, bou_r, bou) # 处理边界条件，并求解代数方程组，得到位移向量u
        dis = np.zeros((n, 2)) # 变形后的节点坐标
        dis[:, 0] = nodes[:, 0] + u[0 : : 2] # 变形后节点的横坐标(u[0 : : 2]:获取u中索引为偶数的元素，即x方向上位移分量)
        dis[:, 1] = nodes[:, 1] + u[1 : : 2] # 变形后节点的纵坐标(u[1 : : 2]:获取u中索引为奇数的元素，即y方向上位移分量)
        # --- 基于当前变形状态更新刚度矩阵及相关数据 ---
        start_time = time.perf_counter()
        temp = stiffness_upd(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic, nondamage)
        end_time = time.perf_counter()
        time_upd = end_time-start_time
        #print("刚度矩阵更新时间：", end_time-start_time)
        #sys.exit()
        kk = temp[0]          # 更新后的刚度矩阵
        num = temp[1]         # 新产生的断键数量
        bond_flag = temp[2]   # 新的键矢量状态
        break_bond = temp[3]  # 新产生的断键列表
        count = temp[4]       # 当前迭代步结束后的断键总数
        print(" -施加边界条件的时间: ", time1, " 求解方程组时间: ", time2, "更新刚度矩阵时间：", time_upd, "  新断键数: ", num, " 断键总数: ", count)
        f.write(str(time1))
        f.write(' ')
        f.write(str(time2))
        f.write(' ')
        f.write(str(time_upd))
        f.write('\n')
    f.close()

    force = kk @ u # 节点的受力情况

    return [kk, u, it_num, bond_flag, break_bond, count, force]
