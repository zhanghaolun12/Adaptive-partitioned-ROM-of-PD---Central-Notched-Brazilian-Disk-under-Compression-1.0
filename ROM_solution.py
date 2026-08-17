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
from scipy.sparse.linalg import svds
from scipy.linalg import svd


def contour_plot(step_start, step_end):
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    elements = elements.astype(int)

    n = len(nodes)
    m = len(elements)

    n0 = str(n)
    m0 = str(m)

    for step in range(step_start, step_end+1, 1):

        elements += 1

        step = str(step)
        dis = np.loadtxt("data\\ROM_result\\dis" + step + ".txt")
        f = open("data\\ROM_plot\\undeformed"+step+".dat", "w")  # 打开/创建dat文件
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
        f = open("data\\ROM_plot\\deformed"+step+".dat", "w")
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

def plot_basis():
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    elements = elements.astype(int)

    n = len(nodes)
    m = len(elements)

    n0 = str(n)
    m0 = str(m)

    POD_basis = np.loadtxt("data\\ROM_result\\POD_basis.txt")
    row, col = POD_basis.shape

    for step in range(1, col+1):
        print(step)

        elements += 1

        basis = POD_basis[:, step - 1]

        step = str(step)

        f = open("data\\ROM_plot\\basis"+step+".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(basis[2 * i]))  # 节点在x方向上的位移
            #f.write('  ')
            #f.write(str(basis[2 * i + 1]))  # 节点在y方向上的位移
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
        elements -= 1

    return 0

def bou_condition(k1, k2, y):
    u = np.cos((y-k1)*np.pi/k2)
    return u

'''
修正快照
'''
def modify_snapshot(snapshot, bou_u, bou_d, bou_l, bou_r):
    snapshot[2 * bou_u] = 0
    snapshot[2 * bou_u + 1] = 0
    snapshot[2 * bou_d] = 0
    snapshot[2 * bou_d + 1] = 0

    return snapshot

def modify_basis(POD_basis, bou_u, bou_d, bou_l, bou_r):
    POD_basis[2 * bou_u] = 0
    POD_basis[2 * bou_u + 1] = 0
    POD_basis[2 * bou_d] = 0
    POD_basis[2 * bou_d + 1] = 0

    return POD_basis

def treat_load(load, bou_u, bou_d, bou_l, bou_r, k1, k2, bou, nodes):
    for i in bou_r:
        load[2 * i] = bou(k1 ,k2, nodes[i, 1])
    return load

'''
计算特解
'''
def particular_solution(bou_u, bou_d, bou_l, bou_r, bou, nodes, n):
    u_ps = np.zeros((2 * n, 1))
    for i in bou_u:
        u_ps[2 * i] = bou
        u_ps[2 * i + 1] = 0

    u_ps[2 * bou_d] = 0
    u_ps[2 * bou_d + 1] = 0

    return u_ps


def reduced_order(h, delta, l, s_crit, E, gn, del_bou, inc_num, key_bond_mic, key_elem, Rate):

    print("==============开始降阶==============\n")

    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    peri_elements = np.loadtxt("data\\mesh\\peri_elements.txt")  # 近场单元

    print("----------读取信息----------")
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

    loaded_data = np.load("data\\result\\stiffness_and_load.npz", allow_pickle=True)
    stiffness = loaded_data['stiffness']
    load = loaded_data['load']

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

    if key_elem == 'CE':  # 连续单元
        stiffness_upd = stiffness_upd_CE
    elif key_elem == 'DE':  # 离散单元
        stiffness_upd = stiffness_upd_DE
    else:
        print('"key_elem"选择错误，请重新输入')
        exit()
    print("----------信息读取完毕----------\n\n")


    print("----------开始采样----------")
    temp = np.loadtxt("data\\result\\dis1.txt")
    snap = np.zeros((len(temp), 10))
    for i in range(1, 11):
        j = str(i)
        print(i)
        FOM_u = np.loadtxt("data\\result\\dis" + j + ".txt")
        FOM_u = FOM_u.reshape(-1, 1)
        snapshot = FOM_u  # 原始快照解
        snapshot = modify_snapshot(snapshot, bou_u, bou_d, bou_l, bou_r)  # 修正快照

        snap[:, i - 1] += snapshot[:, 0]  # 利用修正后的快照生成快照矩阵
        # sys.exit()

    print("----------采样完毕----------\n\n")
    np.savetxt("data\\ROM_result\\snapshots.txt", snap)


    print("----------计算POD基----------")
    start_time = time.perf_counter()
    #U, S, VT = svds(snap, k=80)
    #U, S, VT = U[:, ::-1], S[::-1], VT[::-1, :]
    U, S, VT = svd(snap, full_matrices=False)
    total = np.sum(S)
    for i in range(len(S)):
        if np.sum(S[:i]) / total > Rate:
            num_basis = i
            break
    print("基函数个数为：", num_basis)
    POD_basis = U[:, : num_basis]
    POD_basis = modify_basis(POD_basis, bou_u, bou_d, bou_l, bou_r)
    #sys.exit()
    end_time = time.perf_counter()
    print("POD基计算时间：", end_time-start_time)
    #print(S)
    #print("POD_basis: ", POD_basis)
    np.savetxt("data\\ROM_result\\POD_basis.txt", POD_basis)
    print("----------POD基计算完毕----------\n\n")


    start_time = time.perf_counter()
    ROM_stiff = np.dot(np.dot(np.transpose(POD_basis), stiffness), POD_basis)
    end_time = time.perf_counter()
    ROM_load1 = np.dot(np.transpose(POD_basis), load)
    print("ROM刚度矩阵计算时间：", end_time-start_time, '\n\n')

    f = open("data\\ROM_result\\Iter_time.txt", "w")
    for i in range(inc_num):
        bou = del_bou * (i + 1)
        j = str(i+1)
        tt = 0
        print("----------第", i+1, "个加载求解----------")
        start_time1 = time.perf_counter()
        u_ps = particular_solution(bou_u, bou_d, bou_l, bou_r, bou, nodes, n)
        end_time1 = time.perf_counter()
        print("计算特解时间：", end_time1 - start_time1)
        tt += end_time1 - start_time1
        f.write(str(end_time1 - start_time1))
        f.write(' ')

        start_time2 = time.perf_counter()
        # load = treat_load(load, bou_u, bou_d, bou_l, bou_r, kk1, kk2, bou, nodes)
        # ROM_load1 = np.dot(np.transpose(POD_basis), load)
        ROM_load = ROM_load1 - np.dot(np.dot(np.transpose(POD_basis), stiffness), u_ps)
        end_time2 = time.perf_counter()
        print("ROM载荷向量计算时间：", end_time2 - start_time2)
        tt += end_time2 - start_time2
        f.write(str(end_time2 - start_time2))
        f.write(' ')

        start_time3 = time.perf_counter()
        phi = np.linalg.solve(ROM_stiff, ROM_load)
        end_time3 = time.perf_counter()
        print("求解降阶模型时间：", end_time3 - start_time3)
        tt += end_time3 - start_time3
        f.write(str(end_time3 - start_time3))
        f.write(' ')

        start_time4 = time.perf_counter()
        dis_POD = POD_basis @ phi + u_ps
        end_time4 = time.perf_counter()
        print("数值解重构时间：", end_time4 - start_time4)
        tt += end_time4 - start_time4
        f.write(str(end_time4 - start_time4))
        f.write(' ')

        print("求解总时间：", tt)
        f.write(str(tt))
        f.write('\n')

        num = 1  # 断键数量
        # ------------ 当前加载步下，只要有新的断键出现就更新刚度矩阵并重新求解方程组，直到不再有新的断键出现 --------------
        # 迭代求解
        while num > 0:

            u = dis_POD.ravel()
            dis = np.zeros((n, 2))  # 变形后的节点坐标
            #print(dis[:, 0].shape, nodes[:, 0].shape, u[0::2].ravel().shape)
            dis[:, 0] = nodes[:, 0] + u[0 : : 2]  # 变形后节点的横坐标(u[0 : : 2]:获取u中索引为偶数的元素，即x方向上位移分量)
            dis[:, 1] = nodes[:, 1] + u[1 : : 2]  # 变形后节点的纵坐标(u[1 : : 2]:获取u中索引为奇数的元素，即y方向上位移分量)
            # --- 基于当前变形状态更新刚度矩阵及相关数据 ---
            start_time = time.perf_counter()
            temp = stiffness_upd(stiffness, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic, nondamage)
            end_time = time.perf_counter()
            print("刚度矩阵更新时间：", end_time - start_time)
            # sys.exit()
            stiffness = temp[0]  # 更新后的刚度矩阵
            num = temp[1]  # 新产生的断键数量
            bond_flag = temp[2]  # 新的键矢量状态
            break_bond = temp[3]  # 新产生的断键列表
            count = temp[4]  # 当前迭代步结束后的断键总数
            print('断键数：', num)
            # sys.exit()

            print("------------------------------------\n")

        force = stiffness @ u  # 节点的受力情况

        np.savetxt("data\\ROM_result\\dis" + j + ".txt", u)
    f.close()

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = 'Times New Roman'
    # plt.rcParams['text.usetex'] = True
    plt.figure()
    plt.semilogy(np.linspace(1, 25, 25), S[:25], 'ko-', linewidth=1.5, markeredgecolor='k', markersize=6,
                 markerfacecolor='c')
    plt.xlabel('k', fontstyle='italic', fontsize=12)
    plt.ylabel('Magnitude', fontsize=12)
    plt.title('Singular values', fontsize=12)
    # plt.xlim([0, 20])
    plt.xticks(np.linspace(0, 25, 6))
    plt.grid(True)
    plt.show()

    return 0


if __name__ == "__main__":

    eps = 1 - 1e-04
    h = 2.967707903825988
    reduced_order(h, delta=3.015 * h, l=3.015 * h / (15), s_crit=0.002, E=30, gn=4, del_bou=0.005, inc_num=80, key_bond_mic="expo", key_elem="CE", Rate=eps)

    #contour_plot(step_start=1, step_end=24)

    #plot_basis()


