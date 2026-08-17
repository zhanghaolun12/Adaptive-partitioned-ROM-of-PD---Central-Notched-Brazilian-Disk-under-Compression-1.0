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
import mpmath


def contour_plot(nodes, elements, dis):
    n = len(nodes)
    m = len(elements)

    n0 = str(n)
    m0 = str(m)
    elements += 1

    f = open("data\\ROM_plot\\undeformed.dat", "w")  # 打开/创建dat文件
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
    f = open("data\\ROM_plot\\deformed.dat", "w")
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

def bou_condition(k1, k2, y):
    u = np.cos((y-k1)*np.pi/k2)
    return u

def particular_solution(bou_u, bou_d, bou_l, bou_r, bou, k1, k2, nodes, n):
    u_ps = np.zeros((2 * n, 1))
    for i in bou_r:
        u_ps[2 * i] = bou(k1, k2, nodes[i, 1])

    return u_ps


def reduced_order(nodes, num_basis):

    print("==============开始降阶==============\n")

    n = len(nodes)  # 节点个数

    print("----------读取信息----------")
    bou_u = np.loadtxt("data\\mesh\\bou_u.txt")
    bou_d = np.loadtxt("data\\mesh\\bou_d.txt")
    bou_l = np.loadtxt("data\\mesh\\bou_l.txt")
    bou_r = np.loadtxt("data\\mesh\\bou_r.txt")

    bou_u = bou_u.astype(int)
    bou_d = bou_d.astype(int)
    bou_l = bou_l.astype(int)
    bou_r = bou_r.astype(int)

    loaded_data = np.load("data\\ROM_result\\stiffness_and_load.npz", allow_pickle=True)
    stiffness = loaded_data['stiffness']
    load = loaded_data['load']
    print("----------信息读取完毕----------\n")


    print("----------开始采样----------")
    K1 = np.linspace(0, 200, 10)
    K2 = np.linspace(10, 100, 5)
    bou = bou_condition
    snap = np.zeros((13122, 50))
    i = 1
    for k1 in K1:
        for k2 in K2:
            j = str(i)
            print(i)
            FOM_u = np.loadtxt("data\\result\\dis" + j + ".txt")
            FOM_u = FOM_u.reshape(-1, 1)
            u_ps = particular_solution(bou_u, bou_d, bou_l, bou_r, bou, k1, k2, nodes, n)
            snapshot = FOM_u - u_ps

            snap[:, i-1] += snapshot[:, 0]
            #sys.exit()
            i += 1

    print("----------采样完毕----------\n")
    np.savetxt("data\\ROM_result\\snapshots.txt", snap)

    #sys.exit()

    print("----------计算POD基----------")
    start_time = time.perf_counter()
    U, S, VT = svds(snap, k=20)
    U, S, VT = U[:, ::-1], S[::-1], VT[::-1, :]
    #print(S)
    POD_basis = U[:, : num_basis]
    end_time = time.perf_counter()
    print("POD基计算时间：", end_time-start_time)
    #print("POD_basis: ", POD_basis)
    np.savetxt("data\\ROM_result\\POD_basis.txt", POD_basis)
    print("----------POD基计算完毕----------\n")

    print("----------构造降阶模型----------")
    start_time1 = time.perf_counter()
    u_ps = particular_solution(bou_u, bou_d, bou_l, bou_r, bou, 75, 100, nodes, n)
    end_time1 = time.perf_counter()
    print("计算特解时间：", end_time1-start_time1)

    start_time2 = time.perf_counter()
    #ROM_stiff = np.transpose(POD_basis) @ stiffness @ POD_basis
    #ROM_load = np.transpose(POD_basis) @ load - np.transpose(POD_basis) @ stiffness @ u_ps
    ROM_stiff = np.dot(np.dot(np.transpose(POD_basis), stiffness), POD_basis)
    ROM_load = np.dot(np.transpose(POD_basis), load) - np.dot(np.dot(np.transpose(POD_basis), stiffness), u_ps)
    end_time2 = time.perf_counter()
    print("构造降阶模型时间：", end_time2-start_time2)
    #print(ROM_stiff, ROM_load)
    print("----------降阶模型构造完毕----------\n")

    start_time3 = time.perf_counter()
    a = np.linalg.solve(ROM_stiff, ROM_load)
    end_time3 = time.perf_counter()
    print("求解降阶模型时间：", end_time3-start_time3)
    #print(a)
    dis_POD = POD_basis @ a + u_ps

    np.savetxt("data\\ROM_result\\dis.txt", dis_POD)

    return 0


if __name__ == "__main__":

    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    elements = elements.astype(int)

    reduced_order(nodes, num_basis=10)

    dis = np.loadtxt("data\\ROM_result\\dis.txt")

    contour_plot(nodes, elements, dis)


