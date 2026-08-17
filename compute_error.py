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
import concurrent.futures

def contour_error(step_start, step_end):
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
        error = np.loadtxt("data\\Error\\error" + step + ".txt")
        f = open("data\\ROM_plot\\error"+step+".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(error[i, 0]))  # 节点在x方向上的误差
            f.write('  ')
            f.write(str(error[i, 1]))  # 节点在y方向上的误差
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

        relate_error = np.loadtxt("data\\Error\\relate_error" + step + ".txt")
        f = open("data\\ROM_plot\\relate_error" + step + ".dat", "w")  # 打开/创建dat文件
        f.write("TITLE = Contour_of_Displacement_and_Damage\nVARIABLES = x, y, Ux, Uy\n"
                "ZONE N=" + n0 + ", E=" + m0 + ", F=FEPOINT, ET=QUADRILATERAL\n")
        for i in range(0, n):
            f.write(str(nodes[i, 0]))  # 节点横坐标
            f.write('  ')
            f.write(str(nodes[i, 1]))  # 节点纵坐标
            f.write('  ')
            f.write(str(relate_error[i, 0]))  # 节点在x方向上的误差
            f.write('  ')
            f.write(str(relate_error[i, 1]))  # 节点在y方向上的误差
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

'''
计算绝对/相对误差
'''
def compute_error(step_start, step_end):

    eps = 5e-09
    for i in range(step_start, step_end + 1, 1):
        j = str(i)
        FOM_dis = np.loadtxt("data\\FOM_result\\dis"+j+".txt")
        ROM_dis = np.loadtxt("data\\ROM_result\\dis"+j+".txt")
        FOM_disx = FOM_dis[0 : : 2]
        FOM_disy = FOM_dis[1 : : 2]
        ROM_disx = ROM_dis[0 : : 2]
        ROM_disy = ROM_dis[1 : : 2]
        # 计算绝对误差
        errorx = np.abs(FOM_disx - ROM_disx)
        errory = np.abs(FOM_disy - ROM_disy)

        # 计算相对误差
        relate_errorx = np.where(
            np.abs(FOM_disx) > eps,  # 判断 FOM_disx 是否大于 eps
            errorx / np.abs(FOM_disx),  # 相对误差的正常计算
            errorx  # 当 FOM_disx 接近 0 时，相对误差为绝对误差
        )

        relate_errory = np.where(
            np.abs(FOM_disy) > eps,  # 判断 FOM_disy 是否大于 eps
            errory / np.abs(FOM_disy),  # 相对误差的正常计算
            errory  # 当 FOM_disy 接近 0 时，相对误差为绝对误差
        )

        error = np.column_stack((errorx, errory))
        np.savetxt("data\\Error\\error"+j+".txt", error, delimiter=' ')

        relate_error = np.column_stack((relate_errorx, relate_errory))
        np.savetxt("data\\Error\\relate_error" + j + ".txt", relate_error, delimiter=' ')

    f = open("data\\Error\\relative_error.txt", "w")
    for i in range(step_start, step_end + 1, 1):
        j = str(i)
        RE = np.loadtxt("data\\Error\\relate_error" + j + ".txt")
        max_REx = np.max(RE[:, 0])
        max_REy = np.max(RE[:, 1])
        f.write(str(max_REx))
        f.write(' ')
        f.write(str(max_REy))
        f.write('\n')
    f.close()

    return 0

'''
均方根误差
'''
def compute_RMSE(step_start, step_end):
    f = open("data\\Error\\RMSE_error.txt", "w")
    for i in range(step_start, step_end + 1, 1):
        j = str(i)
        FOM_dis = np.loadtxt("data\\FOM_result\\dis"+j+".txt")
        ROM_dis = np.loadtxt("data\\ROM_result\\dis"+j+".txt")
        FOM_disx = FOM_dis[0 : : 2]
        FOM_disy = FOM_dis[1 : : 2]
        ROM_disx = ROM_dis[0 : : 2]
        ROM_disy = ROM_dis[1 : : 2]
        rmsex = np.sqrt(np.mean((FOM_disx - ROM_disx) ** 2))
        rmsey = np.sqrt(np.mean((FOM_disy - ROM_disy) ** 2))
        f.write(str(rmsex))
        f.write(' ')
        f.write(str(rmsey))
        f.write('\n')
    f.close()

    return 0

'''
相对均方根误差
'''
def compute_RRMSE(step_start, step_end):
    eps = 5e-09
    f = open("data\\Error\\RRMSE_error.txt", "w")
    for i in range(step_start, step_end + 1, 1):
        j = str(i)
        FOM_dis = np.loadtxt("data\\FOM_result\\dis" + j + ".txt")
        ROM_dis = np.loadtxt("data\\ROM_result\\dis" + j + ".txt")
        FOM_disx = FOM_dis[0 : : 2]
        FOM_disy = FOM_dis[1 : : 2]
        ROM_disx = ROM_dis[0 : : 2]
        ROM_disy = ROM_dis[1 : : 2]

        errorx = np.where(np.abs(FOM_disx) > eps, ((FOM_disx - ROM_disx) / FOM_disx)**2, (FOM_disx - ROM_disx)**2)
        rrmsex = np.sqrt(np.mean(errorx))
        errory = np.where(np.abs(FOM_disy) > eps, ((FOM_disy - ROM_disy) / FOM_disy) ** 2, (FOM_disy - ROM_disy) ** 2)
        rrmsey = np.sqrt(np.mean(errory))
        f.write(str(rrmsex))
        f.write(' ')
        f.write(str(rrmsey))
        f.write('\n')
    f.close()

    return 0

'''
相对L2误差
'''
def compute_L2error(step_start, step_end, gn):
    nodes = np.loadtxt("data\\mesh\\nodes.txt")  # 节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt")  # 单元信息
    elements = elements.astype(int)

    temp = gauss_pot(gn)  # 生成高斯积分点及权重系数
    gp = temp[0]  # 积分点
    gc = temp[1]  # 积分权系数
    sha = shape_fe(gp, gn)  # 形函数矩阵
    jac = jacobi_fe(nodes, elements, gp, gn)  # Jacobi行列式：所有单元在不同积分点处的Jacobi行列式

    f = open('data\\Error\\L2_error.txt', 'w')
    for i in range(step_start, step_end + 1):
        j = str(i)
        FOM_dis = np.loadtxt("data\\FOM_result\\dis" + j + ".txt")
        ROM_dis = np.loadtxt("data\\ROM_result\\dis" + j + ".txt")
        '''
        temp1x, temp2x = 0, 0
        temp1y, temp2y = 0, 0
        
        for m in range(0, len(elements)):
            e = elements[m]
            FOM_dis_local = np.array([FOM_dis[2 * e[0]], FOM_dis[2 * e[0] + 1],
                                      FOM_dis[2 * e[1]], FOM_dis[2 * e[1] + 1],
                                      FOM_dis[2 * e[2]], FOM_dis[2 * e[2] + 1],
                                      FOM_dis[2 * e[3]], FOM_dis[2 * e[3] + 1]])
            ROM_dis_local = np.array([ROM_dis[2 * e[0]], ROM_dis[2 * e[0] + 1],
                                      ROM_dis[2 * e[1]], ROM_dis[2 * e[1] + 1],
                                      ROM_dis[2 * e[2]], ROM_dis[2 * e[2] + 1],
                                      ROM_dis[2 * e[3]], ROM_dis[2 * e[3] + 1]])
            for k in range(gn):
                temp1x += (FOM_dis_local @ sha[k, 0, :] - ROM_dis_local @ sha[k, 0, :]) ** 2 * gc[k] * jac[m][k]
                temp2x += (FOM_dis_local @ sha[k, 0, :]) ** 2 * gc[k] * jac[m][k]
                temp1y += (FOM_dis_local @ sha[k, 1, :] - ROM_dis_local @ sha[k, 1, :]) ** 2 * gc[k] * jac[m][k]
                temp2y += (FOM_dis_local @ sha[k, 1, :]) ** 2 * gc[k] * jac[m][k]
        tempx = np.sqrt(temp1x) / np.sqrt(temp2x)
        tempy = np.sqrt(temp1y) / np.sqrt(temp2y)
        '''
        FOM_disx = FOM_dis[0:: 2]
        FOM_disy = FOM_dis[1:: 2]
        ROM_disx = ROM_dis[0:: 2]
        ROM_disy = ROM_dis[1:: 2]
        tempx = np.linalg.norm(FOM_disx - ROM_disx) / np.linalg.norm(FOM_disx)
        tempy = np.linalg.norm(FOM_disy - ROM_disy) / np.linalg.norm(FOM_disy)

        f.write(str(tempx))
        f.write(' ')
        f.write(str(tempy))
        f.write('\n')
    f.close()

    return 0


if __name__ == "__main__":

    N = 23
    print("计算相对误差")
    compute_error(step_start=1, step_end=N)
    print("绘制相对误差图")
    contour_error(step_start=1, step_end=N)
    #print("计算均方根误差")
    #compute_RMSE(step_start=1, step_end=N)
    #print("计算均方相对误差")
    #compute_RRMSE(step_start=1, step_end=N)
    print('计算相对L2误差')
    compute_L2error(step_start=1, step_end=N, gn=4)