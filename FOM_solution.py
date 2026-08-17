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
from stiffness import stiffness_ini
from stiffness import stiffness_upd_CE
from stiffness import stiffness_upd_DE
from iteration import iteration
import time, timeit
import sys
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, save_npz, load_npz


def bou_condition(k1, k2, y):
    u = np.cos((y - k1) * np.pi / k2)
    return u


def contour_plot(step_start, step_end):
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    elements = elements.astype(int)

    n = len(nodes)
    m = len(elements)

    n0 = str(n)
    m0 = str(m)

    for load in range(step_start, step_end + 1, 1):

        elements += 1

        step = str(load)
        dis = np.loadtxt("data\\FOM_result\\dis" + step + ".txt")
        f = open("data\\FOM_plot\\undeformed"+step+".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(dis[2 * i]))  # 节点在x方向上的位移
            f.write('  ')
            f.write(str(dis[2 * i + 1]))  # 节点在y方向上的位移
            f.write('\n')
        for i in range(0, m):
            f.write(str(int(elements[i, 0])))
            f.write('  ')
            f.write(str(int(elements[i, 1])))
            f.write('  ')
            f.write(str(int(elements[i, 2])))
            f.write('  ')
            f.write(str(int(elements[i, 3])))
            f.write('\n')
        f.close()
        # 变形状态下的数据
        deformed = np.zeros((n, 2))
        f = open("data\\FOM_plot\\deformed"+step+".dat", "w")
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0] + dis[2 * i]))  # 变形后的节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1] + dis[2 * i + 1]))  # 变形后的节点纵坐标
            f.write('  ')
            f.write(str(dis[2 * i]))
            f.write('  ')
            f.write(str(dis[2 * i + 1]))
            f.write('\n')
            deformed[i, 0] = dis[2 * i]
            deformed[i, 1] = dis[2 * i + 1]
        for i in range(0, m):
            f.write(str(int(elements[i, 0])))
            f.write('  ')
            f.write(str(int(elements[i, 1])))
            f.write('  ')
            f.write(str(int(elements[i, 2])))
            f.write('  ')
            f.write(str(int(elements[i, 3])))
            f.write('\n')
        f.close()
        elements -= 1

    return 0

'''
***********************************  主函数  ******************************************
h：网格平均尺寸；delta：近场范围尺寸；l：特征长度；s_crit：临界伸长率；E：杨氏模量
gn：积分点个数；del_bou：增量步长；inc_num：增量步数；
key_bond_mic：影响函数类型（常数/线性/指数型）；key_elem：单元类型（CE/DE）
'''


def main(h, delta, l, s_crit, E, gn, del_bou, inc_num, key_bond_mic, key_elem):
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
    shape = shape_fe(gp, gn)  # 形函数矩阵
    dif = differ_peri_fe(shape, gn)  # 近场单元形函数差矩阵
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

    bond_flag = np.zeros((m, m, gn, gn), dtype='int8')  # 键标签，标记质点对之间的键是否断开(对应标量函数miu，取值为0或1：0表示质点对之间的键断开，1表示未断开)
    break_bond = list()  # 记录已发生断裂的键(断键对应的质点对所在的单元索引及质点的局部索引)
    count = np.zeros(1)  # 记录断键总数
    end_time1 = time.perf_counter()
    print("基本信息准备完毕: ", time.strftime(ftime, time.localtime()))
    print("准备基本信息消耗时间：", end_time1 - start_time1)

    print("\n初始化刚度矩阵：", time.strftime(ftime, time.localtime()))
    start_time2 = time.perf_counter()
    temp1 = stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic)  # 初始化刚度矩阵（未施加边界条件）
    end_time2 = time.perf_counter()
    kk = temp1[0]  # 刚度矩阵
    ff = temp1[1]  # 载荷向量

    print("刚度矩阵初始化完毕：", time.strftime(ftime, time.localtime()))
    print('刚度矩阵计算时间：', end_time2 - start_time2)

    #kk_dense = kk.toarray()
    #ff_dense = ff.toarray()
    #np.savez("data\\ROM_result\\stiffness_and_load.npz", stiffness=kk_dense, load=ff_dense)

    # plt.figure()
    # plt.spy(kk)
    # plt.show()
    # sys.exit()
    #     # -------- 单元类型 ---------
    if key_elem == 'CE':  # 连续单元
        stiffness_upd = stiffness_upd_CE
    elif key_elem == 'DE':  # 离散单元
        stiffness_upd = stiffness_upd_DE
    else:
        print('"key_elem"选择错误，请重新输入')
        exit()

    print("\n************************ 迭代求解 ************************")
    f = open('data\\FOM_result\\Iter_time.txt', 'w')
    for i in range(0, inc_num):
        bou = del_bou * (i + 1)
        print("\n-------------------------------------")
        print("  第", i+1, "个增量步开始：", time.strftime(ftime, time.localtime()))
        start_time = time.perf_counter()
        temp = iteration(kk, ff, bond_flag, break_bond, count, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l,
                         a, s_crit, gc, gn, bou_u, bou_d, bou_l, bou_r, bou, bond_mic, nondamage, stiffness_upd)  # 每个增量加载步下迭代求解
        end_time = time.perf_counter()
        print("  共迭代", temp[2], "次")
        print("  第", i+1, "个增量步完毕：", time.strftime(ftime, time.localtime()))
        kk = temp[0]  # 当前加载步下最后一次迭代得到的刚度矩阵
        u = temp[1]  # 当前加载步下最后一次迭代得到的位移向量
        bond_flag = temp[3]  # 到当前加载步为止所有键的状态
        break_bond = temp[4]  # 到当前加载步为止所有的断键列表
        count = temp[5]  # 到当前加载步为止产生的断键总数
        force = temp[6]  # 当前加载步下最后一次迭代求解后节点受力情况
        print("  第", i+1, "个增量步计算时间：", end_time - start_time)
        print("-------------------------------------")
        f.write(str(end_time - start_time))
        f.write('\n')

        j = str(i+1)
        np.savetxt("data\\FOM_result\\dis" + j + ".txt", u)  # 保存当前加载步下的位移信息
        np.savetxt("data\\FOM_result\\sbb" + j + ".txt", break_bond)  # 保存当前加载步为止断键信息
        np.savetxt("data\\FOM_result\\cbb" + j + ".txt", count)  # 保存当前加载步为止断键总数
        np.savetxt("data\\FOM_result\\force" + j + ".txt", force)  # 保存当前加载步节点受力
    f.close()

    return 0


if __name__ == "__main__":
    # 调用主程序执行计算

    h = 2.967707903825988
    main(h, delta=3.015 * h, l=3.015 * h / (15), s_crit=0.002, E=30, gn=4, del_bou=0.005, inc_num=30, key_bond_mic="expo", key_elem="CE")

    #contour_plot(step_start=1, step_end=30)

