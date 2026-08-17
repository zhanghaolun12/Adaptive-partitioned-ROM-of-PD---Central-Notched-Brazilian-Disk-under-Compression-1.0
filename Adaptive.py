'''
**************************** 文件：main.py ****************************
'''
import numpy as np
from prepare import gauss_pot
from prepare import shape_fe
from prepare import differ_peri_fe
from prepare import jacobi_fe
from mat_base import bond_mic_cons
from mat_base import mat_base_cons
from mat_base import bond_mic_line
from mat_base import mat_base_line
from mat_base import bond_mic_expo
from mat_base import mat_base_expo
from stiffness_ROM import stiffness_ini
from stiffness_ROM import stiffness_upd_CE
from stiffness_ROM import stiffness_upd_DE
from Adaptive_iteration import Adaptive_iteration
import time, timeit
import sys
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, save_npz, load_npz
from scipy.sparse.linalg import svds
from scipy.linalg import svd

'''
修正快照
'''
def modify_snapshot(snapshot, bou_u, bou_d, bou_l, bou_r):
    snapshot[2 * bou_u + 1] = 0
    snapshot[2 * bou_d + 1] = 0
    snapshot[2 * 5] = 0
    snapshot[2 * 11] = 0

    return snapshot
'''
修正POD基
'''
def modify_basis(POD_basis, bou_u, bou_d, bou_l, bou_r):
    POD_basis[2 * bou_u + 1] = 0
    POD_basis[2 * bou_d + 1] = 0
    POD_basis[2 * 5] = 0
    POD_basis[2 * 11] = 0

    return POD_basis

'''
计算特解
'''
def particular_solution(bou_u, bou_d, bou_l, bou_r, bou, nodes, n):
    u_ps = np.zeros((2 * n, 1))
    u_ps[2 * bou_u + 1] = -bou
    u_ps[2 * 5] = 0

    u_ps[2 * 11] = 0
    u_ps[2 * bou_d + 1] = bou

    return u_ps

'''
***********************************  主函数  ******************************************
h：网格平均尺寸；delta：近场范围尺寸；l：特征长度；s_crit：临界伸长率；E：杨氏模量
gn：积分点个数；del_bou：增量步长；inc_num：增量步数；
key_bond_mic：影响函数类型（常数/线性/指数型）；key_elem：单元类型（CE/DE）
'''


def main(h, delta, l, s_crit, E, gn, del_bou, inc_num, key_bond_mic, key_elem, Rate):
    ftime = "%H:%M:%S"  # 时间显示格式：时：分：秒

    print("准备基本信息：", time.strftime(ftime, time.localtime()))  # 输出当前时间
    start_time1 = time.perf_counter()

    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    peri_elements = np.loadtxt("data\\mesh\\peri_elements.txt")  # 近场单元
    # ------ 边界点信息 -------
    bou_u = np.loadtxt("data\\mesh\\bou_u.txt")
    bou_d = np.loadtxt("data\\mesh\\bou_d.txt")
    bou_l = np.loadtxt("data\\mesh\\bou_l.txt")
    bou_r = np.loadtxt("data\\mesh\\bou_r.txt")

    nondamage = np.loadtxt("data\\mesh\\nondamage.txt")

    elements = elements.astype(int)
    peri_elements = peri_elements.astype(int)
    bou_u = bou_u.astype(int)
    bou_d = bou_d.astype(int)
    bou_l = bou_l.astype(int)
    bou_r = bou_r.astype(int)

    nondamage = nondamage.astype(int)

    n = len(nodes)  # 节点个数
    m = len(elements)  # 单元个数
    peri_m = len(peri_elements)  # 近场单元个数

    temp = gauss_pot(gn)  # 生成高斯积分点及权重系数
    gp = temp[0]  # 积分点
    gc = temp[1]  # 积分权系数
    sha = shape_fe(gp, gn)  # 形函数矩阵
    dif = differ_peri_fe(sha, gn)  # 近场单元形函数差矩阵
    jac = jacobi_fe(nodes, elements, gp, gn)  # Jacobi行列式：所有单元在不同积分点处的Jacobi行列式

    # -------------------------- 选择影响函数 ------------------------------
    if key_bond_mic == 'cons':  # 常数型
        a = mat_base_cons(delta, E)  # 微模量系数
        bond_mic = bond_mic_cons  # 一根键的微模量值
    elif key_bond_mic == 'line':  # 线性
        a = mat_base_line(delta, E)
        bond_mic = bond_mic_line
    elif key_bond_mic == 'expo':  # 指数型
        a = mat_base_expo(delta, l, E)
        bond_mic = bond_mic_expo
    else:
        print('"key_bond_mic"选择错误，请重新输入')
        exit()

    #     # -------- 单元类型 ---------
    if key_elem == 'CE':  # 连续单元
        stiffness_upd = stiffness_upd_CE
    elif key_elem == 'DE':  # 离散单元
        stiffness_upd = stiffness_upd_DE
    else:
        print('"key_elem"选择错误，请重新输入')
        exit()

    bond_flag = np.zeros((m, m, gn, gn), dtype='int8')  # 键标签，标记质点对之间的键是否断开(对应标量函数miu，取值为0或1：0表示质点对之间的键断开，1表示未断开)
    break_bond = list()  # 记录已发生断裂的键(断键对应的质点对所在的单元索引及质点的局部索引)
    count = np.zeros(1)  # 记录断键总数
    ele_flag = np.zeros((m, 2), dtype='int8') # 单元标签，ele_flag[:, 0]标记单元内是否存在断键; ele_flag[:, 1]标记单元是否为为可能发生断裂的单元
    alpha = np.zeros(n)  # 初始化模型转换函数
    end_time1 = time.perf_counter()
    print("基本信息准备完毕: ", time.strftime(ftime, time.localtime()))
    print("准备基本信息消耗时间：", end_time1 - start_time1)

    loaded_data = np.load("data\\result\\stiffness_and_load.npz", allow_pickle=True)
    kk = loaded_data['stiffness'] # 初始刚度矩阵
    ff = loaded_data['load']      # 初始载荷向量

    # plt.figure()
    # plt.spy(kk)
    # plt.show()
    # sys.exit()


    print("----------开始采样----------")
    temp = np.loadtxt("data\\result\\dis1.txt")
    #temp = np.loadtxt("F:\Program\PD-code\example\Central Notched Brazilian Disk under Compression6\\result\\dis1.txt")
    snap = np.zeros((len(temp), len(range(57, 98, 2))))
    k = 0
    for i in range(57, 98, 2):
        j = str(i)
        print(i)
        FOM_u = np.loadtxt("data\\result\\dis" + j + ".txt")
        #FOM_u = np.loadtxt("F:\Program\PD-code\example\Central Notched Brazilian Disk under Compression6\\result\\dis"+j+".txt")
        FOM_u = FOM_u.reshape(-1, 1)
        snapshot = FOM_u  # 原始快照解
        snapshot = modify_snapshot(snapshot, bou_u, bou_d, bou_l, bou_r)  # 修正快照

        snap[:, k] += snapshot[:, 0]  # 利用修正后的快照生成快照矩阵
        k += 1
        # sys.exit()
    print("快照个数：", k)

    print("----------采样完毕----------\n\n")
    np.savetxt("data\\ROM_result\\snapshots.txt", snap)

    print("----------计算POD基----------")
    start_time = time.perf_counter()
    # U, S, VT = svds(snap, k=80)
    # U, S, VT = U[:, ::-1], S[::-1], VT[::-1, :]
    U, S, VT = svd(snap, full_matrices=False)
    total = np.sum(S)
    for i in range(len(S)):
        if np.sum(S[:i]) / total > Rate:
            num_basis = i
            break
    print("基函数个数为：", num_basis)
    POD_basis = U[:, : num_basis]
    POD_basis = modify_basis(POD_basis, bou_u, bou_d, bou_l, bou_r)
    #plt.figure()
    #plt.semilogy(S)
    #plt.show()
    #sys.exit()
    end_time = time.perf_counter()
    print("POD基计算时间：", end_time - start_time)
    # print(S)
    # print("POD_basis: ", POD_basis)
    np.savetxt("data\\ROM_result\\POD_basis.txt", POD_basis)
    print("----------POD基计算完毕----------\n\n")

    start_time = time.perf_counter()
    ROM_stiff_ini = np.dot(np.dot(np.transpose(POD_basis), kk), POD_basis)
    end_time = time.perf_counter()
    ROM_load1_ini = np.dot(np.transpose(POD_basis), ff)
    print("初始化ROM刚度矩阵计算时间：", end_time - start_time, '\n\n')

    print("\n************************ 迭代求解 ************************")
    f = open("data\\result\\Iter_time.txt", "w")
    iter_time = 0
    for i in range(inc_num):
        bou = del_bou * (i + 1)
        print("\n-------------------------------------")
        print("  第", i + 1, "个增量步开始：", time.strftime(ftime, time.localtime()))

        start_time1 = time.perf_counter()
        u_ps = particular_solution(bou_u, bou_d, bou_l, bou_r, bou, nodes, n)
        end_time1 = time.perf_counter()
        print("计算特解时间：", end_time1 - start_time1)

        if np.all(alpha == 0):
            start_time2 = time.perf_counter()
            ROM_load_ini = ROM_load1_ini - np.dot(np.dot(np.transpose(POD_basis), kk), u_ps)
            end_time2 = time.perf_counter()
            print("ROM载荷向量计算时间：", end_time2 - start_time2)

        start_time = time.perf_counter()
        temp = Adaptive_iteration(kk, ff, bond_flag, break_bond, count, nodes, peri_elements, elements, n, peri_m, dif, jac, h, delta, l,
                                  a, s_crit, gc, gn, bou_u, bou_d, bou_l, bou_r, bou, bond_mic, nondamage, stiffness_upd,
                                  POD_basis, ROM_stiff_ini, ROM_load_ini, u_ps, ele_flag, alpha)  # 每个增量加载步下迭代求解
        end_time = time.perf_counter()
        iter_time += (end_time - start_time)
        print("  共迭代", temp[2], "次")
        print("  第", i + 1, "个增量步完毕：", time.strftime(ftime, time.localtime()))

        kk = temp[0]  # 当前加载步下最后一次迭代得到的刚度矩阵
        u = temp[1]  # 当前加载步下最后一次迭代得到的位移向量
        bond_flag = temp[3]  # 到当前加载步为止所有键的状态
        break_bond = temp[4]  # 到当前加载步为止所有的断键列表
        count = temp[5]  # 到当前加载步为止产生的断键总数
        force = temp[6]  # 当前加载步下最后一次迭代求解后节点受力情况
        alpha = temp[7]  # 当前加载步下更新后的模型转换函数
        ele_flag = temp[8] # 当前加载步结束后的单元状态
        print("  第", i + 1, "个增量步计算时间：", end_time - start_time)
        f.write(str(end_time - start_time))
        f.write('\n')
        print("-------------------------------------")

        j = str(i + 1)
        np.savetxt("data\\ROM_result\\dis" + j + ".txt", u)  # 保存当前加载步下的位移信息
        np.savetxt("data\\ROM_result\\sbb" + j + ".txt", break_bond)  # 保存当前加载步为止断键信息
        np.savetxt("data\\ROM_result\\cbb" + j + ".txt", count)  # 保存当前加载步为止断键总数
        np.savetxt("data\\ROM_result\\force" + j + ".txt", force)  # 保存当前加载步节点受力
        np.savetxt("data\\ROM_result\\alpha" + j + ".txt", alpha)
        np.savetxt("data\\ROM_result\\ele_flag" + j + ".txt", ele_flag)

        print("迭代总时间：", iter_time)
        print("断键总数：", count[0])
    f.close()

    return 0


if __name__ == "__main__":
    # 调用主程序执行计算

    eps = 1 - 1e-04
    h = 0.9583303196384726
    main(h, delta=3.015 * h, l=3.015 * h / (15), s_crit=0.02, E=3.1, gn=4, del_bou=0.006, inc_num=100, key_bond_mic="expo", key_elem="CE", Rate = eps)

    # 默认值
    # delta = 3.015*h
    # l = delta / 15