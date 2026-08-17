'''
*************************** 文件：prepare.py ***************************
'''
import numpy as np
from numba import jit

'''
生成高斯积分点及其权系数
'''
def gauss_pot(gn):

    if gn == 1: # 一点高斯积分
        gp = np.array([[0, 0]]) # 积分点
        gc = np.array([2]) # 权重系数
    elif gn == 4: # 四点高斯积分
        gp = np.array([[-0.577350, -0.577350], [-0.577350, 0.577350], [0.577350, 0.577350], [0.577350, -0.577350]])
        gc = np.array([1, 1, 1, 1])
    
    elif gn == 9:
        gp = np.array([[-0.774597, -0.774597], [-0.774597, 0], [-0.774597, 0.774597], [0, -0.774597], [0, 0], [0, 0.774597],
                      [0.774597, -0.774597], [0.774597, 0], [0.774597, 0.774597]])
        gc = np.array([0.308641, 0.493826, 0.308641, 0.493826, 0.790122, 0.493826, 0.308641, 0.493826, 0.308641])
    elif gn == 16:
        gp = np.array([[-0.861136, -0.861136], [-0.861136, -0.339981], [-0.861136, 0.339981], [-0.861136, 0.861136],
                       [-0.339981, -0.861136], [-0.339981, -0.339981], [-0.339981, 0.339981], [-0.339981, 0.861136],
                       [0.339981, -0.861136], [0.339981, -0.339981], [0.339981, 0.339981], [0.339981, 0.861136],
                       [0.861136, -0.861136], [0.861136, -0.339981], [0.861136, 0.339981], [0.861136, 0.861136]])
        gc = np.array([0.121002, 0.226851, 0.226851, 0.121002, 0.226851, 0.425293, 0.425293, 0.226851,
                       0.226851, 0.425293, 0.425293, 0.226851, 0.121002, 0.226851, 0.226851, 0.121002])

    return [gp, gc]



# ----------------------------------------- 生成有限单元的形函数矩阵------------------------------------------
def shape_fe(gp, gn):
# gp: 高斯积分点；gn：积分点个数
    sha = list() # 单元形函数矩阵列表，列表元素表示在某个积分点处的单元形函数矩阵
    for i in range(0, gn): # 遍历所有积分点
        temp = np.zeros((2, 8))
        temp[0, 0] = temp[1, 1] = (1 - gp[i, 0]) * (1 - gp[i, 1]) / 4 # 节点形函数在高斯点处函数值
        temp[0, 2] = temp[1, 3] = (1 + gp[i, 0]) * (1 - gp[i, 1]) / 4
        temp[0, 4] = temp[1, 5] = (1 + gp[i, 0]) * (1 + gp[i, 1]) / 4
        temp[0, 6] = temp[1, 7] = (1 - gp[i, 0]) * (1 + gp[i, 1]) / 4
        sha.append(temp)

    sha = np.array(sha)

    return sha


'''
# -------------------------------------------------- 生成近场单元的形函数差矩阵 -----------------------------------------
def differ_peri_fe(sha, gn):
# sha：单元形函数矩阵（列表）；gn：积分点个数
    dif = list() # 近场单元形函数差矩阵（列表）
    for i in range(0, gn):
        for j in range(0, gn):
            dif.append(np.array([sha[j][0, :].tolist() + (-sha[i][0, :]).tolist(),    # 形函数x方向坐标部分
                                 sha[j][1, :].tolist() + (-sha[i][1, :]).tolist()]))  # 形函数y方向坐标部分

    dif = np.array(dif)

    return dif



# ------------------------------------------------ 计算jacobi行列式的值 -------------------------------------------
def jacobi_fe(nodes, elements, gp, gn):
# nodes：节点信息；elements：单元信息（四节点矩形单元）
# gp：高斯积分点；gn：积分点个数
    der = list()
    for i in range(0, gn):
        temp = np.zeros((2, 4)) # 数组：第一行存储四个形函数关于横坐标偏导数在积分点处的值，第二行存储形函数关于纵坐标偏导数在积分点处的值
        # 形函数关于自然坐标的偏导数在积分点处的值
        temp[0, 0] = -(1 - gp[i, 1]) / 4
        temp[0, 1] = +(1 - gp[i, 1]) / 4
        temp[0, 2] = +(1 + gp[i, 1]) / 4
        temp[0, 3] = -(1 + gp[i, 1]) / 4
        temp[1, 0] = -(1 - gp[i, 0]) / 4
        temp[1, 1] = -(1 + gp[i, 0]) / 4
        temp[1, 2] = +(1 + gp[i, 0]) / 4
        temp[1, 3] = +(1 - gp[i, 0]) / 4
        der.append(temp)

    jac = list() # 存储Jacobi行列式，每行表示每个网格单元在不同积分点处的Jacobi行列式值
    nodes_x = nodes[:, 0] # 节点横坐标
    nodes_y = nodes[:, 1] # 节点纵坐标
    # 遍历所有单元
    for i in range(0, len(elements)):
        jac_loc = list() # 单元i对应的局部Jacobi行列式
        e = elements[i] # 单元i节点索引
        x = nodes_x[e]  # 单元i所有节点横坐标
        y = nodes_y[e]  # 单元i所有节点纵坐标
        # 遍历所有积分点，计算每个积分点对应的Jacobi矩阵
        for j in range(0, gn):
            temp = np.zeros((2, 2)) # 数组：积分点j对应的Jacobi矩阵
            temp[0, 0] = der[j][0] @ x
            temp[0, 1] = der[j][0] @ y
            temp[1, 0] = der[j][1] @ x
            temp[1, 1] = der[j][1] @ y

            temp1 = np.linalg.det(temp) # 计算在积分点j处的Jacobi矩阵行列式
            jac_loc.append(temp1)
        jac.append(jac_loc)

    jac = np.array(jac)

    return jac
'''


#@jit(nopython=True)
def shape_fe(gp, gn):
    # gp: 高斯积分点；gn：积分点个数
    sha = np.zeros((gn, 2, 8))  # 初始化单元形函数矩阵

    # 计算形函数在各积分点的值
    sha[:, 0, 0] = sha[:, 1, 1] = (1 - gp[:, 0]) * (1 - gp[:, 1]) / 4
    sha[:, 0, 2] = sha[:, 1, 3] = (1 + gp[:, 0]) * (1 - gp[:, 1]) / 4
    sha[:, 0, 4] = sha[:, 1, 5] = (1 + gp[:, 0]) * (1 + gp[:, 1]) / 4
    sha[:, 0, 6] = sha[:, 1, 7] = (1 - gp[:, 0]) * (1 + gp[:, 1]) / 4

    return sha


#@jit(nopython=True)
def differ_peri_fe(sha, gn):
    # sha：单元形函数矩阵（列表）；gn：积分点个数
    dif = np.zeros((gn * gn, 2, 2 * sha.shape[2]))  # 初始化近场单元形函数差矩阵

    for i in range(gn):
        for j in range(gn):
            dif[i * gn + j, 0, :] = np.hstack((sha[j, 0, :], -sha[i, 0, :]))  # 形函数x方向坐标部分
            dif[i * gn + j, 1, :] = np.hstack((sha[j, 1, :], -sha[i, 1, :]))  # 形函数y方向坐标部分

    return dif


#@jit(nopython=True)
def jacobi_fe(nodes, elements, gp, gn):
    # nodes：节点信息；elements：单元信息（四节点矩形单元）
    # gp：高斯积分点；gn：积分点个数

    # 形函数关于自然坐标的偏导数在积分点处的值
    der = np.zeros((gn, 2, 4))
    der[:, 0, 0] = -(1 - gp[:, 1]) / 4
    der[:, 0, 1] = +(1 - gp[:, 1]) / 4
    der[:, 0, 2] = +(1 + gp[:, 1]) / 4
    der[:, 0, 3] = -(1 + gp[:, 1]) / 4
    der[:, 1, 0] = -(1 - gp[:, 0]) / 4
    der[:, 1, 1] = -(1 + gp[:, 0]) / 4
    der[:, 1, 2] = +(1 + gp[:, 0]) / 4
    der[:, 1, 3] = +(1 - gp[:, 0]) / 4

    # 初始化存储Jacobi行列式的数组
    jac = np.zeros((len(elements), gn))

    nodes_x = nodes[:, 0]  # 节点横坐标
    nodes_y = nodes[:, 1]  # 节点纵坐标

    # 遍历所有单元
    for i, e in enumerate(elements):
        x = nodes_x[e]  # 单元i所有节点横坐标
        y = nodes_y[e]  # 单元i所有节点纵坐标

        # 计算每个积分点对应的Jacobi矩阵
        for j in range(gn):
            temp = np.zeros((2, 2))
            temp[0, 0] = np.dot(der[j, 0], x)
            temp[0, 1] = np.dot(der[j, 0], y)
            temp[1, 0] = np.dot(der[j, 1], x)
            temp[1, 1] = np.dot(der[j, 1], y)

            jac[i, j] = np.linalg.det(temp)  # 计算在积分点j处的Jacobi矩阵行列式

    return jac
