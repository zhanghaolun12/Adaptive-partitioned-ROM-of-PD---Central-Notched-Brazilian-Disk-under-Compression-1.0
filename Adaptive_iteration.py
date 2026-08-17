'''
**************************** 文件：iteration.py ************************
'''
import numpy as np
from scipy.sparse.linalg import spsolve, gmres
from scipy.sparse import csr_matrix
# import matplotlib.pyplot as plt
import sys
import time
from scipy.linalg import svd


'''
修正POD基
'''
def modify_basis(POD_basis, bou_u, bou_d, bou_l, bou_r):
    POD_basis[2 * bou_u + 1] = 0
    POD_basis[2 * bou_u] = 0
    POD_basis[2 * bou_d] = 0
    POD_basis[2 * bou_d + 1] = 0

    return POD_basis

'''
控制每个增量载荷步下的迭代计算
'''
def Adaptive_iteration(kk, ff, bond_flag, break_bond, count, nodes, peri_elements, elements,  n, peri_m, dif, jac, h, delta, l, a, s_crit,gc, gn, bou_u, bou_d, bou_l, bou_r, bou,
                       bond_mic, nondamage, stiffness_upd, POD_basis, ROM_stiff_ini, ROM_load_ini, u_ps, ele_flag, alpha):
    # a：微模量系数；bou：当前增量步下的位移加载；bond_mic：单根键的微模量值
    # stiffness_upd：更新刚度矩阵时采用的单元类型
    f = open("data\\ROM_result\\adapt_time.txt", 'a')
    it_num = 0  # 迭代次数
    num = 1  # 断键数量
    # ------------ 当前加载步下，只要有新的断键出现就更新刚度矩阵并重新求解方程组，直到不再有新的断键出现 --------------
    # 迭代求解
    while num > 0:
        K = kk
        F = ff
        it_num += 1

        if np.all(alpha == 0): # 没有损伤区域，对全域降阶
            ROM_time = 0
            start_time3 = time.perf_counter()
            ar = np.linalg.solve(ROM_stiff_ini, ROM_load_ini)
            end_time3 = time.perf_counter()
            solving_time = end_time3 - start_time3

            start_time4 = time.perf_counter()
            u = POD_basis @ ar + u_ps
            end_time4 = time.perf_counter()
            reproduct_time = end_time4 - start_time4
            u = u.ravel()
        else: # 存在损伤区域，进行局部降阶
            # ----------- 重新划分载荷向量 ------------
            start_time = time.perf_counter()
            zero_idx = np.where(alpha == 0)[0]
            index_r = np.empty(len(zero_idx) * 2, dtype=int)
            index_r[0::2] = 2 * zero_idx
            index_r[1::2] = 2 * zero_idx + 1

            nonzero_idx = np.nonzero(alpha)[0]
            index_f = np.empty(len(nonzero_idx) * 2, dtype=int)
            index_f[0::2] = 2 * nonzero_idx
            index_f[1::2] = 2 * nonzero_idx + 1
            #index_r = np.array([[2 * i, 2 * i + 1] for i in np.where(alpha == 0)[0]]).flatten()
            #index_f = np.array([[2 * i, 2 * i + 1] for i in np.nonzero(alpha)[0]]).flatten()

            index_bou_f1 = bou_u[np.isin(bou_u, nonzero_idx)]
            if len(index_bou_f1) > 0:
                K[2 * index_bou_f1 + 1, :] = 0
                K[2 * index_bou_f1 + 1, 2 * index_bou_f1 + 1] = 1
                F[2 * index_bou_f1 + 1] = -bou
                K[2 * 11, :] = 0
                K[2 * 11, 2 * 11] = 1
                F[2 * 11] = 0
            index_bou_f2 = bou_d[np.isin(bou_d, nonzero_idx)]
            if len(index_bou_f2) > 0:
                K[2 * index_bou_f2 + 1, :] = 0
                K[2 * index_bou_f2 + 1, 2 * index_bou_f2 + 1] = 1
                F[2 * index_bou_f2 + 1] = bou
                K[2 * 5, :] = 0
                K[2 * 5, 2 * 5] = 1
                F[2 * 5] = 0

            PPOD_basis = POD_basis[index_r] # 更新POD基
            P_u_ps = u_ps[index_r] # 更新特解
            F_rr = F[index_r] # ROM区域对应的载荷向量
            F_ff = F[index_f] # FOM区域对应的载荷向量
            # ----------- 重新划分刚度矩阵 ------------
            kk_ff = K[np.ix_(index_f, index_f)]  # FOM区域刚度矩阵
            kk_fr = K[np.ix_(index_f, index_r)]
            kk_rf = K[np.ix_(index_r, index_f)]
            kk_rr = K[np.ix_(index_r, index_r)]  # ROM区域刚度矩阵
            # ----------- 构建局部降阶模型 ------------
            k_rr = np.dot(np.dot(np.transpose(PPOD_basis), kk_rr), PPOD_basis)
            k_fr = np.dot(kk_fr, PPOD_basis)
            k_rf = np.dot(np.transpose(PPOD_basis), kk_rf)
            F_f = F_ff - np.dot(kk_fr, P_u_ps)
            F_r = np.dot(np.transpose(PPOD_basis), F_rr) - np.dot(np.dot(np.transpose(PPOD_basis), kk_rr), P_u_ps)

            PROM_k = np.block([[kk_ff, k_fr],
                           [k_rf, k_rr]])  # 重构刚度矩阵
            PROM_F = np.vstack((F_f, F_r)) # 重构载荷向量
            end_time = time.perf_counter()
            ROM_time = end_time - start_time
            # ----------- 求解局部降阶模型 ------------
            start_time = time.perf_counter()
            temp_u = np.linalg.solve(PROM_k, PROM_F)
            #PROM_k_sparse = csr_matrix(PROM_k)
            #PROM_F_sparse = PROM_F
            #temp_u = spsolve(PROM_k_sparse, PROM_F_sparse)
            #print(f"temp_u shape: {temp_u.shape}")
            end_time = time.perf_counter()
            solving_time = end_time - start_time

            start_time = time.perf_counter()
            u_f = temp_u[:len(F_ff)].ravel()
            ar = temp_u[len(F_ff):]
            u_r = PPOD_basis @ ar + P_u_ps
            u_r = u_r.ravel()
            u = np.zeros(2 * n)
            #print(f"u shape: {u.shape}")
            #print(f"uf shape: {u_f.shape}")
            #print(f"ur shape: {u_r.shape}")
            u[index_f] = u_f
            u[index_r] = u_r
            end_time = time.perf_counter()
            reproduct_time = end_time - start_time

        dis = np.zeros((n, 2))  # 变形后的节点坐标
        dis[:, 0] = nodes[:, 0] + u[0:: 2]  # 变形后节点的横坐标(u[0 : : 2]:获取u中索引为偶数的元素，即x方向上位移分量)
        dis[:, 1] = nodes[:, 1] + u[1:: 2]  # 变形后节点的纵坐标(u[1 : : 2]:获取u中索引为奇数的元素，即y方向上位移分量)
        # --- 基于当前变形状态更新刚度矩阵及相关数据 ---
        start_time = time.perf_counter()
        temp = stiffness_upd(kk, bond_flag, break_bond, count, dis, nodes, elements, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic,
                             nondamage, ele_flag, alpha)
        end_time = time.perf_counter()
        time_upd = end_time - start_time
        # sys.exit()
        kk = temp[0]  # 更新后的刚度矩阵
        num = temp[1]  # 新产生的断键数量
        bond_flag = temp[2]  # 新的键矢量状态
        break_bond = temp[3]  # 新产生的断键列表
        count = temp[4]  # 当前迭代步结束后的断键总数
        ele_flag = temp[5] # 当前迭代结束后单元的损伤状态
        alpha = temp[6] # 更新后的模型转换函数
        print("-构建局部降阶模型时间：", ROM_time, " 求解局部降阶模型时间：", solving_time, " 重构数值解时间：", reproduct_time, "更新刚度矩阵时间：", time_upd, "  新断键数: ", num, " 断键总数: ", count)
        f.write(str(ROM_time))
        f.write(' ')
        f.write(str(solving_time))
        f.write(' ')
        f.write(str(reproduct_time))
        f.write(' ')
        f.write(str(time_upd))
        f.write(' ')
        # sys.exit()
    f.close()

    force = kk @ u  # 节点的受力情况



    return [kk, u, it_num, bond_flag, break_bond, count, force, alpha, ele_flag]
