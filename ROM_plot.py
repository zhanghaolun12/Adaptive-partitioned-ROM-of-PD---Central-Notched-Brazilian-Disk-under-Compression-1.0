'''
**************************** 文件：plot.py ****************************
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
import matplotlib.pyplot as plt

'''
********************** 统计一个节点属于几个有限单元 **********************
'''


def nodes_tager(elements, n, m):
    nodes_tag = np.zeros(n, dtype=int)  # 节点标签，每个元素表示对应节点所属的单元个数
    for i in range(0, m):
        nodes_tag[elements[i, :]] += 1

    return nodes_tag


'''
******************************* 临界能量耗散 *********************************
'''


def total_energy(nodes, peri_elements, m, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    te = np.zeros(m)  # 每个单元的临界能量耗散
    for k in range(0, peri_m):
        e = peri_elements[k]  # 近场单元e_k
        energy = 0
        xy = np.array([nodes[e[0], 0], nodes[e[0], 1], nodes[e[1], 0], nodes[e[1], 1], nodes[e[2], 0], nodes[e[2], 1],
                       nodes[e[3], 0], nodes[e[3], 1],
                       nodes[e[4], 0], nodes[e[4], 1], nodes[e[5], 0], nodes[e[5], 1], nodes[e[6], 0], nodes[e[6], 1],
                       nodes[e[7], 0], nodes[e[7], 1]])

        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]  # 积分点之间的形函数差矩阵
                xi = dif_bond @ xy  # 积分点之间的相对位置矢量
                s0 = np.linalg.norm(xi)  # 积分点之间的距离

                c0 = bond_mic(s0, h, delta, l, a)  # 微模量系数
                energy += 0.25 * c0 * s_crit ** 2 * s0 ** 4 * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 单根键的临界能量耗散

        te[e[8]] += energy
        te[e[9]] += energy

    return te


'''
****************************************************** 断裂能密度 *******************************************************
'''


def fracture_energy(nodes, elements, m, dif, jac, h, delta, l, a, s_crit, gc, gn, break_bond, f_m, bond_mic):
    # f_m：断键总数
    fe = np.zeros(m)  # 每个单元的断裂能密度
    if f_m == 1:  # 只有一根键发生断裂
        e0 = elements[break_bond[1]]  # 单元e0的节点索引
        e1 = elements[break_bond[0]]  # 单元e1的节点索引
        xy = np.array(
            [nodes[e1[0], 0], nodes[e1[0], 1], nodes[e1[1], 0], nodes[e1[1], 1], nodes[e1[2], 0], nodes[e1[2], 1],
             nodes[e1[3], 0], nodes[e1[3], 1],  # 单元e1的节点坐标
             nodes[e0[0], 0], nodes[e0[0], 1], nodes[e0[1], 0], nodes[e0[1], 1], nodes[e0[2], 0], nodes[e0[2], 1],
             nodes[e0[3], 0], nodes[e0[3], 1]])  # 单元e0的节点坐标

        dif_bond = dif[break_bond[2] + gn * break_bond[3]]
        xi = dif_bond @ xy
        s0 = np.linalg.norm(xi)

        c0 = bond_mic(s0, h, delta, l, a)
        energy = 0.25 * c0 * s_crit ** 2 * s0 ** 4 * \
                 jac[break_bond[0]][break_bond[2]] * jac[break_bond[1]][break_bond[3]] * gc[break_bond[2]] * gc[
                     break_bond[3]]
        fe[break_bond[1]] += energy
        fe[break_bond[0]] += energy
    else:
        for k in range(0, f_m):
            e0 = elements[break_bond[k, 1]]
            e1 = elements[break_bond[k, 0]]
            xy = np.array(
                [nodes[e1[0], 0], nodes[e1[0], 1], nodes[e1[1], 0], nodes[e1[1], 1], nodes[e1[2], 0], nodes[e1[2], 1],
                 nodes[e1[3], 0], nodes[e1[3], 1],
                 nodes[e0[0], 0], nodes[e0[0], 1], nodes[e0[1], 0], nodes[e0[1], 1], nodes[e0[2], 0], nodes[e0[2], 1],
                 nodes[e0[3], 0], nodes[e0[3], 1]])

            dif_bond = dif[break_bond[k, 2] + gn * break_bond[k, 3]]
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)

            c0 = bond_mic(s0, h, delta, l, a)
            energy = 0.25 * c0 * s_crit ** 2 * s0 ** 4 * \
                     jac[break_bond[k, 0]][break_bond[k, 2]] * jac[break_bond[k, 1]][break_bond[k, 3]] * gc[
                         break_bond[k, 2]] * gc[break_bond[k, 3]]
            fe[break_bond[k, 1]] += energy
            fe[break_bond[k, 0]] += energy

    return fe


'''
************************************ 绘制损伤云图 ************************************
'''


def contour_plot(h, delta, l, s_crit, E, gn, step_start, step_end, key_bond_mic):
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 读取节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 读取单元信息
    peri_elements = np.loadtxt("data\\mesh\\peri_elements.txt")  # 读取近场单元信息
    elements = elements.astype(int)
    peri_elements = peri_elements.astype(int)
    n = len(nodes)  # 节点数
    m = len(elements)  # 单元数
    peri_m = len(peri_elements)  # 近场单元数
    print('--------------------------------------')
    print("|    {:8s} {:8d}".format('网格节点数：', n), '|'.rjust(10))
    print("|    {:8s} {:8d}".format('网格单元数：', m), '|'.rjust(10))
    print("|    {:8s} {:8d}".format('近场单元数：', peri_m), '|'.rjust(10))
    print('--------------------------------------')

    nodes_tag = nodes_tager(elements, n, m)  # 节点标签，记录每个节点所属的单元个数
    temp = gauss_pot(gn)  # 获取高斯积分点和权重系数
    gp = temp[0]  # 高斯积分点
    gc = temp[1]  # 权重系数
    sha = shape_fe(gp, gn)  # 所有积分点处的形函数矩阵
    dif = differ_peri_fe(sha, gn)  # 形函数差矩阵
    jac = jacobi_fe(nodes, elements, gp, gn)  # Jacobi行列式
    if key_bond_mic == 'cons':
        a = mat_base_cons(delta, E)
        bond_mic = bond_mic_cons
    elif key_bond_mic == 'line':
        a = mat_base_line(delta, E)
        bond_mic = bond_mic_line
    elif key_bond_mic == 'expo':
        a = mat_base_expo(delta, l, E)
        bond_mic = bond_mic_expo
    else:
        print('"key_bond_mic"选择错误，请重新输入')
        exit()
    # 单元临界能量耗散
    te = total_energy(nodes, peri_elements, m, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic)

    for load in range(step_start, step_end + 1, 1):
        print("\n-------------------------------------")
        print("第", load, "加载步")
        step = str(load)
        dis = np.loadtxt("data\\ROM_result\\dis" + step + ".txt")  # 获取当前加载步计算得到的位移

        f_m = np.loadtxt("data\\ROM_result\\cbb" + step + ".txt")  # 当前加载步结束时的断键总数
        f_m = f_m.astype(int)
        if f_m > 0:  # 存在断键
            break_bond = np.loadtxt("data\\ROM_result\\sbb" + step + ".txt")  # 所有断键
            break_bond = break_bond.astype(int)
            # 单元断裂能密度
            fe = fracture_energy(nodes, elements, m, dif, jac, h, delta, l, a, s_crit, gc, gn, break_bond, f_m,
                                 bond_mic)
        else:
            fe = np.zeros(m)

        elem_dam = np.zeros(m)  # 单元损伤值：单元的断裂能与总能量耗散之比
        for i in range(0, m):
            elem_dam[i] = fe[i] / te[i]

        dam = np.zeros(n)  # 节点损伤值：单元损伤值除以节点所属单元的数量
        for i in range(0, m):
            dam[elements[i, :]] += elem_dam[i] / nodes_tag[elements[i, :]]
        print("最大位移值：", np.max(dis))
        print("最小位移值：", np.min(dis))
        print("最大损伤值：", np.max(dam))
        print("-------------------------------------")

        n0 = str(n)
        m0 = str(m)
        elements += 1

        # ---------------------- 将计算结果输出为Tecplot可读的.dat文件格式 -------------------------
        # 未变形状态下的数据
        f = open("data\\ROM_plot\\undeformed" + step + ".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy, Dam\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(dis[2 * i]))  # 节点在x方向上的位移
            f.write('  ')
            f.write(str(dis[2 * i + 1]))  # 节点在y方向上的位移
            f.write('  ')
            f.write(str(dam[i]))  # 节点的损伤值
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
        f = open("data\\ROM_plot\\deformed" + step + ".dat", "w")
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy, Dam\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0] + dis[2 * i]))  # 变形后的节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1] + dis[2 * i + 1]))  # 变形后的节点纵坐标
            f.write('  ')
            f.write(str(dis[2 * i]))
            f.write('  ')
            f.write(str(dis[2 * i + 1]))
            f.write('  ')
            f.write(str(dam[i]))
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

    '''
    scale = 0 # 取值0/1：0表示绘制未变形状态下的损伤图，1表示绘制变形状态下的损伤图
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.figure(1)
    plt.scatter(nodes[:, 0] + scale * deformed[:, 0], nodes[:, 1] + scale * deformed[:, 1], c=dam, cmap='coolwarm')
    plt.colorbar(label='Damage')
    #plt.axis('equal')
    plt.axis('off')
    plt.show()
    '''

    return 0


'''
***************************** 绘制加载过程中的力-位移变化曲线 *****************************
'''


def curve_plot(del_bou, step_end):
    bou_p = np.loadtxt("data\\mesh\\bou_u.txt")  # 上边界节点
    bou_p = bou_p.astype(int)

    dis = np.zeros(step_end + 1)  # 每个增量步下的位移加载
    force = np.zeros(step_end + 1)  # 每个加载步下的力
    for i in range(1, step_end + 1):
        dis[i] = i * del_bou  # 位移加载值
        step = str(i)
        load = np.loadtxt("data\\ROM_result\\force" + step + ".txt")  # 获取当前加载步下节点受到的力
        for j in bou_p:  # 遍历所有上边界节点
            force[i] += load[int(2 * j + 1)]  # 所有上边界节点受到的x方向上的力的总和
        force[i] /= len(bou_p)  # 所有上边界节点受到的y方向上的力的平均值

    force_dis = np.zeros((step_end + 1, 2))  # 力-位移
    force_dis[:, 0] += dis  # 位移加载
    force_dis[:, 1] += force  # 平均受力
    np.savetxt("data\\ROM_plot\\force_displacement.txt", force_dis)

    step_end0 = str(step_end)
    f = open("data\\ROM_plot\\force_displacement.dat", "w")
    f.write("TITLE = Force_Displacement_Curve\nVARIABLES = Displacement, Force\n"
            "ZONE I=" + step_end0 + ", F=POINT\n")
    for i in range(0, step_end + 1):
        f.write(str(force_dis[i, 0]))
        f.write('  ')
        f.write(str(force_dis[i, 1]))
        f.write('\n')
    f.close()

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = 'Times New Roman'
    plt.figure()
    plt.plot(force_dis[:, 0], -force_dis[:, 1], 'o-')
    plt.xlabel('Displacement (mm)', fontdict={'size': 12})
    plt.ylabel("Force (N)", fontdict={'size': 12})
    plt.xticks(size=12)
    plt.yticks(size=12)
    plt.grid(True, which="both", linewidth=0.5)
    # 设置边框粗细
    ax = plt.gca()
    ax.spines['top'].set_linewidth(1.5)
    ax.spines['right'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.show()


def damage_domain(step_start, step_end):
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 读取节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 读取单元信息
    elements = elements.astype(int)

    n = len(nodes)  # 节点数
    m = len(elements)  # 单元数

    for load in range(step_start, step_end + 1, 1):
        print("\n-------------------------------------")
        print("第", load, "加载步")
        step = str(load)
        alpha = np.loadtxt("data\\ROM_result\\alpha" + step + ".txt")  # 获取当前加载步计算得到的位移

        n0 = str(n)
        m0 = str(m)
        elements += 1

        # ---------------------- 将计算结果输出为Tecplot可读的.dat文件格式 -------------------------
        # 未变形状态下的数据
        f = open("data\\ROM_plot\\damage" + step + ".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, alpha\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(alpha[i]))  # 节点在x方向上的位移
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



# 绘制云图
N = 100
h = 0.9583303196384726
#contour_plot(h, delta=3.015 * h, l=3.015 * h / (15), s_crit=0.02, E=3.1, gn=4, step_start=1, step_end=N, key_bond_mic="expo")
# 绘制力-位移曲线
curve_plot(del_bou=0.006, step_end=N)

#damage_domain(step_start=1, step_end=N)
