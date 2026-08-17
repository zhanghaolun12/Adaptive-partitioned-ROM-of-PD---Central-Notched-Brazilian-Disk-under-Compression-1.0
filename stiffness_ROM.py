'''
************************** 文件：stiffness.py **************************
'''
import numpy as np
from scipy.sparse import csr_matrix
from multiprocessing import Pool
import multiprocessing as mp
from numba import jit
#from concurrent.futures import ThreadPoolExecutor, as_completed
import concurrent.futures
#from threading import Thread
#from joblib import Parallel, delayed
#from dask import delayed, compute
#import dask.array as da
import sys
import time
from scipy.spatial import KDTree
import math


def judge_crack2(x0, y0, x1, y1, a0, b0, a1, b1):
    # (x0,y0),(x1,y1)表示第一条线段的端点
    # (a0,b0),(a1,b1)表示另一条线段的端点

    # 判断投影区间是否有交集
    if max(min(x0, x1), min(a0, a1)) > min(max(x0, x1), max(a0, a1)) or \
            max(min(y0, y1), min(b0, b1)) > min(max(y0, y1), max(b0, b1)):
        return False

    line_ab = (a1 - a0, b1 - b0)
    line_xy = (x1 - x0, y1 - y0)
    p_ab = np.cross((x0 - a0, y0 - b0), line_ab) * np.cross((x1 - a0, y1 - b0), line_ab)
    p_xy = np.cross((a0 - x0, b0 - y0), line_xy) * np.cross((a1 - x0, b1 - y0), line_xy)

    # 判断叉乘结果是否都小于0
    if p_ab < 0 and p_xy < 0:
        return True
    else:
        return False
'''
查询可能发生损伤的单元
'''
def damage_msh_KDTree(nodes, elements, new_crit_elements, ele_flag, alpha, delta, cra):

    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    # 构建 KD-Tree：将所有单元的重心构建成KD树
    tree = KDTree(centroids)

    for i in new_crit_elements:
        x0, y0 = centroids[i]

        # 使用 KD-Tree 进行范围查询：找到所有在给定半径内的单元索引(并排序)
        indices = tree.query_ball_point([x0, y0], delta, p=math.inf, return_sorted=True)

        for j in indices:
            if ele_flag[j, 0] == 1 or ele_flag[j, 1] == 1:
                continue

            x1, y1 = centroids[j]

            flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
            if True not in flag:
                ele_flag[j, 1] = 1
                alpha[elements[j]] = 1

    return ele_flag, alpha

'''
************************************************ 生成刚度矩阵及载荷向量 **************************************************
'''
'''
def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    # nodes：节点信息；peri_elements：近场单元；n：节点个数；peri_m：近场单元个数；dif：近场单元形函数差矩阵；jac：Jacobi行列式
    # a：微模量系数；bond_mic：单根键的微模量值；h：网格尺寸；delta：近场范围尺寸；l：特征长度；gc：积分点；gn：积分点个数
    row_k = list()
    col_k = list()
    val_k = list()
    #----------------------- 遍历所有近场单元 -------------------------
    for k in range(0, peri_m):
        e = peri_elements[k] # 近场单元k所包含的两个单元的节点索引及单元索引（长度：4+4+1+1=10）
        # 近场单元节点坐标
        xy = np.array([nodes[e[0],0], nodes[e[0],1], nodes[e[1],0], nodes[e[1],1], nodes[e[2],0], nodes[e[2],1], nodes[e[3],0], nodes[e[3],1],  # 第一个单元节点坐标
                       nodes[e[4],0], nodes[e[4],1], nodes[e[5],0], nodes[e[5],1], nodes[e[6],0], nodes[e[6],1], nodes[e[7],0], nodes[e[7],1]]) # 第二个单元节点坐标

        # --------- 计算单元刚度矩阵 ---------
        ke = np.zeros((16, 16)) # 单刚：16×16方阵（16个自由度）
        # 计算积分
        for i in range(0, gn):     # 遍历单元e_i内的积分点
            for j in range(0, gn): # 遍历单元e_j内的积分点
                dif_bond = dif[j + i * gn] # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
                xi = dif_bond @ xy # 两积分点形成的键：将形函数分别与两个单元的节点坐标进行插值得到积分点在两单元内的物理坐标，然后横纵坐标相减，得到两个单元内对应积分点的相对位置
                s0 = np.linalg.norm(xi) # 计算两个积分点之间的距离（键长）
                d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi) # 计算微模量张量 (np.outer: 向量外积，张量运算)
                #print(d)
                ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 计算单元刚度矩阵 (np.transpose表示转置)
        if e[8] == e[9]: # 若两个单元为同一个单元，积分只计算一次即可
            ke *= 0.5
            
        # e_p：单元刚度矩阵元素对应的全局索引
        e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,  # 第一个单元节点对应的位移分量全局索引
                        2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1]) # 第二个单元节点对应的位移分量全局索引
                        
        e_row_k = np.repeat(e_p, 16).tolist()    # np.repeat: 重复数组中的元素，将数组e_p中的每个元素依次重复相同次数
        e_col_k = np.tile(e_p, 16).tolist()      # np.tile: 复制数组，将数组e_p整体沿着其第一个维度重复16次
        e_val_k = np.reshape(ke, (256)).tolist() # 将单元刚度矩阵ke调整为16*16=256的一维数组
        
        # a.extend(b): 将列表 b 中的元素逐一添加到列表 a 的末尾
        row_k.extend(e_row_k) # 单元刚度矩阵元素对应的全局行索引
        col_k.extend(e_col_k) # 单元刚度矩阵元素对应的全局列索引
        val_k.extend(e_val_k) # 单刚矩阵元素对应总刚中的非零元素值

    # ------------- 组装总刚度矩阵及载荷向量 --------------
    # 初始总刚度矩阵(矩阵大小为2n×2n，因为每个节点对应两个位移分量，所以共2n个未知量)
    kk = csr_matrix((val_k, (row_k, col_k)), shape = (2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape = (2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape = (2 * n, 1)) # 初始总载荷向量(csr_matrix: 创建压缩稀疏矩阵，相同位置的元素可累加)

    return [kk, ff]
'''
'''
def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    # 预估的最大条目数
    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    # ----------------------- 遍历所有近场单元 -------------------------
    idx = 0
    tot_time = 0
    for k in range(peri_m):
        start_time = time.perf_counter()
        e = peri_elements[k]
        #xy = np.array([nodes[e[0],0], nodes[e[0],1], nodes[e[1],0], nodes[e[1],1], nodes[e[2],0], nodes[e[2],1], nodes[e[3],0], nodes[e[3],1],
        #               nodes[e[4],0], nodes[e[4],1], nodes[e[5],0], nodes[e[5],1], nodes[e[6],0], nodes[e[6],1], nodes[e[7],0], nodes[e[7],1]])

        xy = nodes[e[:8], :2].flatten()

        # --------- 计算单元刚度矩阵 ---------
        ke = np.zeros((16, 16))

        for i in range(gn):
            for j in range(gn):
                dif_bond = dif[j + i * gn]
                xi = dif_bond @ xy
                s0 = np.linalg.norm(xi)
                d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
                ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]

        if e[8] == e[9]:
            ke *= 0.5

        #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
        #                2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
        e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

        e_row_k = np.repeat(e_p, 16)
        e_col_k = np.tile(e_p, 16)
        e_val_k = ke.flatten()

        end_time = time.perf_counter()
        tot_time += (end_time-start_time)

        end_idx = idx + 16 * 16
        row_k[idx:end_idx] = e_row_k
        col_k[idx:end_idx] = e_col_k
        val_k[idx:end_idx] = e_val_k
        idx = end_idx
        
    print("计算单刚时间：", tot_time)
    
    # 组装总刚度矩阵及载荷向量
    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))  # 初始总载荷向量(csr_matrix: 创建压缩稀疏矩阵，相同位置的元素可累加)

    return [kk, ff]
'''
'''
def compute_element_stiffness(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic):

    e = peri_elements[k]

    xy = nodes[e[:8], :2].flatten()

    ke = np.zeros((16, 16))
    for i in range(0, gn):
        for j in range(0, gn):
            dif_bond = dif[j + i * gn]
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)
            d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
            ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]

    if e[8] == e[9]:
        ke *= 0.5

    e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

    e_row_k = np.repeat(e_p, 16)
    e_col_k = np.tile(e_p, 16)
    # e_val_k = np.reshape(ke, (256))
    e_val_k = ke.flatten()

    return e_row_k, e_col_k, e_val_k

def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):

    stat_time = time.perf_counter()
    results = [compute_element_stiffness(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic) for k in range(peri_m)]
    end_time = time.perf_counter()
    print("计算单刚时间：", end_time-stat_time)
    
    row_k = np.concatenate([result[0] for result in results])
    col_k = np.concatenate([result[1] for result in results])
    val_k = np.concatenate([result[2] for result in results])

    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))

    return [kk, ff]
'''
'''
# ------------------------- 并行程序 ----------------------------
def compute_element_stiffness(args):
    k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic = args
    e = peri_elements[k]
    #xy = np.array([nodes[e[0],0], nodes[e[0],1], nodes[e[1],0], nodes[e[1],1], nodes[e[2],0], nodes[e[2],1], nodes[e[3],0], nodes[e[3],1],
    #               nodes[e[4],0], nodes[e[4],1], nodes[e[5],0], nodes[e[5],1], nodes[e[6],0], nodes[e[6],1], nodes[e[7],0], nodes[e[7],1]])
    xy = nodes[e[:8], :2].flatten()

    ke = np.zeros((16, 16))
    for i in range(0, gn):
        for j in range(0, gn):
            dif_bond = dif[j + i * gn]
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)
            d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
            ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]

    if e[8] == e[9]:
        ke *= 0.5

    #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
    #                2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
    e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

    e_row_k = np.repeat(e_p, 16)
    e_col_k = np.tile(e_p, 16)
    e_val_k = ke.flatten()
    
    return e_row_k, e_col_k, e_val_k

def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):

    stat_time = time.perf_counter()
    args = [(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic) for k in range(peri_m)]
    with Pool(processes=8) as pool:
        results = pool.map(compute_element_stiffness, args)

    end_time = time.perf_counter()
    print("计算单刚时间：", end_time-stat_time)

    row_k = np.concatenate([result[0] for result in results])
    col_k = np.concatenate([result[1] for result in results])
    val_k = np.concatenate([result[2] for result in results])

    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))

    return [kk, ff]
'''
# ------------------------------------------------ Numba -------------------------------------------------
'''
@jit(nopython=True)
def compute_ke(e, nodes, dif, jac_e8, jac_e9, bond_mic, gc, gn, h, delta, l, a):
    xy = nodes[e[:8], :2].flatten()
    ke = np.zeros((16, 16))
    for i in range(gn):
        for j in range(gn):
            dif_bond = dif[j + i * gn]
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)
            d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
            ke += np.transpose(dif_bond) @ d @ dif_bond * jac_e8[j] * jac_e9[i] * gc[j] * gc[i]

    if e[8] == e[9]:
        ke *= 0.5

    e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
                   2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])

    e_row_k = np.outer(e_p, np.ones(16)).flatten()
    e_col_k = np.outer(np.ones(16), e_p).flatten()
    e_val_k = ke.flatten()

    return e_row_k, e_col_k, e_val_k

def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    # 预估的最大条目数
    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    idx = 0
    tot_time = 0
    for k in range(peri_m):
        start_time = time.perf_counter()
        e = peri_elements[k]
        #xy = np.array([nodes[e[0], 0], nodes[e[0], 1], nodes[e[1], 0], nodes[e[1], 1], nodes[e[2], 0], nodes[e[2], 1], nodes[e[3], 0], nodes[e[3], 1],
        #               nodes[e[4], 0], nodes[e[4], 1], nodes[e[5], 0], nodes[e[5], 1], nodes[e[6], 0], nodes[e[6], 1], nodes[e[7], 0], nodes[e[7], 1]])

        e_row_k, e_col_k, e_val_k = compute_ke(e, nodes, dif, jac[e[8]], jac[e[9]], bond_mic, gc, gn, h, delta, l, a)

        end_time = time.perf_counter()
        tot_time += (end_time-start_time)

        end_idx = idx + 16 * 16
        row_k[idx:end_idx] = e_row_k
        col_k[idx:end_idx] = e_col_k
        val_k[idx:end_idx] = e_val_k
        idx = end_idx

    print("计算单刚时间：", tot_time)

    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))

    return [kk, ff]
'''

'''
@jit(nopython=True)
def compute_ke(e, nodes, dif, jac_e8, jac_e9, bond_mic, gc, gn, h, delta, l, a):

    xy = nodes[e[:8], :2].flatten()

    ke = np.zeros((16, 16))
    for i in range(gn):
        for j in range(gn):
            dif_bond = dif[j + i * gn]
            print(dif_bond.shape)
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)
            d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
            ke += np.transpose(dif_bond) @ d @ dif_bond * jac_e8[j] * jac_e9[i] * gc[j] * gc[i]

    if e[8] == e[9]:
        ke *= 0.5

    return ke

def compute_element_stiffness(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    e = peri_elements[k]

    ke = compute_ke(e, nodes, dif, jac[e[8]], jac[e[9]], bond_mic, gc, gn, h, delta, l, a)

    e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

    e_row_k = np.repeat(e_p, 16)
    e_col_k = np.tile(e_p, 16)
    e_val_k = ke.flatten()

    return e_row_k, e_col_k, e_val_k

def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    start_time = time.perf_counter()
    results = [compute_element_stiffness(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic) for k in range(peri_m)]
    end_time = time.perf_counter()
    print("计算单刚时间：", end_time - start_time)

    row_k = np.concatenate([result[0] for result in results])
    col_k = np.concatenate([result[1] for result in results])
    val_k = np.concatenate([result[2] for result in results])

    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))

    return [kk, ff]
'''
# ----------------------------- 并行程序 -----------------------------

@jit(nopython=True)
def compute_ke(e, nodes, dif, jac_e8, jac_e9, bond_mic, gc, gn, h, delta, l, a):
    xy = nodes[e[:8], :2].flatten()
    ke = np.zeros((16, 16))
    for i in range(gn):
        for j in range(gn):
            dif_bond = dif[j + i * gn]
            xi = dif_bond @ xy
            s0 = np.linalg.norm(xi)
            d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)
            ke += np.transpose(dif_bond) @ d @ dif_bond * jac_e8[j] * jac_e9[i] * gc[j] * gc[i]

    if e[8] == e[9]:
        ke *= 0.5

    return ke

def compute_element_stiffness(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic):
    e = peri_elements[k]

    ke = compute_ke(e, nodes, dif, jac[e[8]], jac[e[9]], bond_mic, gc, gn, h, delta, l, a)

    #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
    #                2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
    e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

    e_row_k = np.repeat(e_p, 16)
    e_col_k = np.tile(e_p, 16)
    e_val_k = ke.flatten()

    return e_row_k, e_col_k, e_val_k

def stiffness_ini(nodes, peri_elements, n, peri_m, dif, jac, a, h, delta, l, gc, gn, bond_mic):

    # 创建进程池
    pool = mp.Pool(processes=8)

    start_time = time.perf_counter()

    # 准备并行计算的参数
    args = [(k, peri_elements, nodes, dif, jac, a, h, delta, l, gc, gn, bond_mic) for k in range(peri_m)]

    # 并行计算每个元素的刚度矩阵
    results = pool.starmap(compute_element_stiffness, args)

    end_time = time.perf_counter()
    print("计算单刚时间：", end_time - start_time)

    row_k = np.concatenate([result[0] for result in results])
    col_k = np.concatenate([result[1] for result in results])
    val_k = np.concatenate([result[2] for result in results])

    kk = csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    ff = csr_matrix(([], ([], [])), shape=(2 * n, 1))

    return [kk, ff]

# ======================================================================================================================

'''
基于断键信息为连续单元更新刚度矩阵
'''
'''
def stiffness_upd_CE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    # kk：前一迭代步总刚；bond_flag：键标签，标记键是否断开；break_bond：断键列表，存储相应的质点对信息；count：记录断键总数；dis：变形后节点坐标；
    # nodes：原始节点坐标；peri_elements：近场单元；n：节点个数；peri_m：近场单元个数；dif：近场单元的形函数差矩阵；jac：Jacobi行列式；
    # h：网格尺寸；delta：近场范围尺寸；l：特征长度；a：微模量系数；s_crit：临界伸长率；gc：积分点；gn：积分点个数；bond_mic：单根键微模量值
    num = 0        # 本次迭代新产生的断键数量
    row_k = list() # 全局行索引
    col_k = list() # 全局列索引
    val_k = list() # 总刚中非零元素值

    for k in range(0, peri_m): # 遍历所有近场单元
        e = peri_elements[k] # 近场单元e_k
        # 近场单元原始节点坐标
        xy = np.array([nodes[e[0],0], nodes[e[0],1], nodes[e[1],0], nodes[e[1],1], nodes[e[2],0], nodes[e[2],1], nodes[e[3],0], nodes[e[3],1],  # 单元e_j节点坐标
                       nodes[e[4],0], nodes[e[4],1], nodes[e[5],0], nodes[e[5],1], nodes[e[6],0], nodes[e[6],1], nodes[e[7],0], nodes[e[7],1]]) # 单元e_i节点坐标
        # 变形后近场单元节点坐标
        uv = np.array([dis[e[0],0], dis[e[0],1], dis[e[1],0], dis[e[1],1], dis[e[2],0], dis[e[2],1], dis[e[3],0], dis[e[3],1],  # 单元e_j节点坐标
                       dis[e[4],0], dis[e[4],1], dis[e[5],0], dis[e[5],1], dis[e[6],0], dis[e[6],1], dis[e[7],0], dis[e[7],1]]) # 单元e_i节点坐标
        # -------------- 计算单元刚度矩阵 ---------------
        # 注：如果近场单元中没有新的键发生断裂，则不需要再重新计算单刚，如果有新的断键产生，则需要重新计算相应的单刚
        ke = np.zeros((16, 16)) # 单元刚度矩阵
        flag = False # 标签：标记键是否断开
        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
                xi = dif_bond @ xy          # 两积分点形成的键（相对位置矢量）
                new_xi = dif_bond @ uv      # 变形后的键（变形后的相对位置矢量）
                s0 = np.linalg.norm(xi)     # 变形前键长
                s1 = np.linalg.norm(new_xi) # 变形后键长
                
                if e[8] == e[9] and j == i: # 如果两个连续单元为同一单元，且积分点重合，则伸长量为0
                    s = 0
                else:
                    s = (s1 - s0) / s0 # 相对伸长率
                # 如果变形后质点对之间的相对伸长率大于临界伸长率，则质点对之间的键发生断裂(之前未发生断裂，而是新的断键产生)，并重新计算单元刚度矩阵(用于之后更新总刚)
                if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:
                    break_bond.append((e[8], e[9], j, i)) # 将新出现的断键对应的质点对所在单元的索引及质点的局部索引存入断键列表中(break_bond列表元素为元组类型)
                    bond_flag[e[8], e[9], j, i] = 1       # 将键标签置为1，表示该键发生断裂
                    num += 1       # 新的断键数加一
                    count[0] += 1  # 断键总数加一
                    flag = True # 表示当前质点对之间的键发生断裂

                    d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)   # 计算微模量张量
                    ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 键发生断裂，重新计算单元刚度矩阵
        # -------- 如果近场单元中产生新的断键，则根据重新计算的单刚更新总刚中相应的矩阵元素值 -------- #
        if flag:
            if e[8] == e[9]:
                ke *= 0.5

            e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,  # 第一个单元节点对应的位移分量全局索引
                            2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1]) # 第二个单元节点对应的位移分量全局索引
            e_row_k = np.repeat(e_p, 16).tolist()
            e_col_k = np.tile(e_p, 16).tolist()
            e_val_k = np.reshape(ke, (256)).tolist()

            row_k.extend(e_row_k)
            col_k.extend(e_col_k)
            val_k.extend(e_val_k)
    # 遍历完所有近场单元后，对于产生新断键的近场单元，计算得到了新的单刚，基于这些单刚数据，更新总刚
    kk -= csr_matrix((val_k, (row_k, col_k)), shape = (2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape = (2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
'''
'''
def stiffness_upd_CE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    # kk：前一迭代步总刚；bond_flag：键标签，标记键是否断开；break_bond：断键列表，存储相应的质点对信息；count：记录断键总数；dis：变形后节点坐标；
    # nodes：原始节点坐标；peri_elements：近场单元；n：节点个数；peri_m：近场单元个数；dif：近场单元的形函数差矩阵；jac：Jacobi行列式；
    # h：网格尺寸；delta：近场范围尺寸；l：特征长度；a：微模量系数；s_crit：临界伸长率；gc：积分点；gn：积分点个数；bond_mic：单根键微模量值
    num = 0  # 本次迭代新产生的断键数量
    # 预估的最大条目数
    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    idx = 0
    for k in range(peri_m):  # 遍历所有近场单元
        e = peri_elements[k]  # 近场单元e_k
        # 近场单元原始节点坐标
        xy = nodes[e[:8], :2].flatten()  # 近场单元原始节点坐标
        uv = dis[e[:8], :].flatten()  # 变形后近场单元节点坐标

        # -------------- 计算单元刚度矩阵 ---------------
        # 注：如果近场单元中没有新的键发生断裂，则不需要再重新计算单刚，如果有新的断键产生，则需要重新计算相应的单刚
        ke = np.zeros((16, 16))  # 单元刚度矩阵
        flag = False  # 标签：标记键是否断开
        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
                xi = dif_bond @ xy  # 两积分点形成的键（相对位置矢量）
                new_xi = dif_bond @ uv  # 变形后的键（变形后的相对位置矢量）
                s0 = np.linalg.norm(xi)  # 变形前键长
                s1 = np.linalg.norm(new_xi)  # 变形后键长

                s = (s1 - s0) / s0 if e[8] != e[9] or j != i else 0  # 计算相对伸长率

                # 如果变形后质点对之间的相对伸长率大于临界伸长率，则质点对之间的键发生断裂(之前未发生断裂，而是新的断键产生)，并重新计算单元刚度矩阵(用于之后更新总刚)
                if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:
                    break_bond.append((e[8], e[9], j, i))  # 将新出现的断键对应的质点对所在单元的索引及质点的局部索引存入断键列表中(break_bond列表元素为元组类型)
                    bond_flag[e[8], e[9], j, i] = 1  # 将键标签置为1，表示该键发生断裂
                    num += 1  # 新的断键数加一
                    count[0] += 1  # 断键总数加一
                    flag = True  # 表示当前质点对之间的键发生断裂

                    d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)  # 计算微模量张量
                    ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 键发生断裂，重新计算单元刚度矩阵

        # -------- 如果近场单元中产生新的断键，则根据重新计算的单刚更新总刚中相应的矩阵元素值 -------- #
        if flag:

            if e[8] == e[9]:
                ke *= 0.5

            #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1, # 第一个单元节点对应的位移分量全局索引
            #              2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])  # 第二个单元节点对应的位移分量全局索引
            e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

            e_row_k = np.repeat(e_p, 16)
            e_col_k = np.tile(e_p, 16)
            e_val_k = np.reshape(ke, (256))

            end_idx = idx + 16 * 16
            row_k[idx:end_idx] = e_row_k
            col_k[idx:end_idx] = e_col_k
            val_k[idx:end_idx] = e_val_k
            idx = end_idx

    # 遍历完所有近场单元后，对于产生新断键的近场单元，计算得到了新的单刚，基于这些单刚数据，更新总刚
    kk -= csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
'''
'''
def upd_element_stiffness(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic):
    #e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic = args
    f = open("bond_flag2.txt",'a')
    xy = nodes[e[:8], :2].flatten()  # 近场单元原始节点坐标
    uv = dis[e[:8], :].flatten()  # 变形后近场单元节点坐标
    ke = np.zeros((16, 16))  # 单元刚度矩阵
    flag = False  # 标签：标记键是否断开
    new_break_bond = list()
    new_count = 0
    for i in range(0, gn):
        for j in range(0, gn):
            dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
            xi = dif_bond @ xy  # 两积分点形成的键（相对位置矢量）
            new_xi = dif_bond @ uv  # 变形后的键（变形后的相对位置矢量）
            s0 = np.linalg.norm(xi)  # 变形前键长
            s1 = np.linalg.norm(new_xi)  # 变形后键长

            s = (s1 - s0) / s0 if e[8] != e[9] or j != i else 0  # 计算相对伸长率
            f.write(str(s))
            f.write(' ')
            f.write(str(bond_flag[e[8], e[9], j, i]))
            f.write('\n')
            # 如果变形后质点对之间的相对伸长率大于临界伸长率，则质点对之间的键发生断裂(之前未发生断裂，而是新的断键产生)，并重新计算单元刚度矩阵(用于之后更新总刚)
            if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:

                new_break_bond.append((e[8], e[9], j, i))  # 将新出现的断键对应的质点对所在单元的索引及质点的局部索引存入断键列表中(break_bond列表元素为元组类型)
                bond_flag[e[8], e[9], j, i] = 1  # 将键标签置为1，表示该键发生断裂
                new_count += 1
                flag = True  # 表示当前质点对之间的键发生断裂

                d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)  # 计算微模量张量
                ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 键发生断裂，重新计算单元刚度矩阵

    # -------- 如果近场单元中产生新的断键，则根据重新计算的单刚更新总刚中相应的矩阵元素值 -------- #
    if flag:

        if e[8] == e[9]:
            ke *= 0.5

        e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取单刚对应的全局索引

        e_row_k = np.repeat(e_p, 16)
        e_col_k = np.tile(e_p, 16)
        e_val_k = ke.flatten()

        return e_row_k, e_col_k, e_val_k, new_break_bond, new_count
    else:
        return None

def stiffness_upd_CE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    num = 0  # 本次迭代新产生的断键数量
    # 预估的最大条目数
    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    with Manager() as manager:
        bond_flag_shared = manager.dict()  # 使用 Manager().dict() 来支持元组索引
        for index, value in np.ndenumerate(bond_flag):
            bond_flag_shared[index] = value
        args = [(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic) for e in peri_elements]
        with Pool(processes=8) as pool:
            results = pool.starmap(upd_element_stiffness, args)
        idx = 0
        for result in results:
            if result is not None:
                e_row_k, e_col_k, e_val_k, new_break_bond, new_count = result
                end_idx = idx + 16 * 16
                row_k[idx:end_idx] = e_row_k
                col_k[idx:end_idx] = e_col_k
                val_k[idx:end_idx] = e_val_k
                idx = end_idx

                break_bond.extend(new_break_bond)
                num += new_count
                count[0] += new_count
        for index, value in bond_flag_shared.items():
            bond_flag[index] = value  # 更新全局 bond_flag

    kk -= csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
'''
# ------------------------------------ Numba ---------------------------------------

@jit(nopython=True)
def process_element(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic, nondamage):
    xy = nodes[e[:8], :2].flatten()  # 近场单元原始节点坐标
    uv = dis[e[:8], :].flatten()     # 变形后近场单元节点坐标

    ke = np.zeros((16, 16))  # 单元刚度矩阵
    flag = False             # 标签：标记键是否断开
    flag_temp = False
    new_count = 0 # 近场单元上新产生的断键数量
    label = 0
    new_break_bond = list()

    if e[8] in nondamage or e[9] in nondamage:
        return None

    for i in range(gn):
        for j in range(gn):
            dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵
            xi = dif_bond @ xy          # 变形前键的相对位置矢量
            new_xi = dif_bond @ uv      # 变形后的键的相对位置矢量
            s0 = np.linalg.norm(xi)     # 变形前键长
            s1 = np.linalg.norm(new_xi) # 变形后键长
            s = (s1 - s0) / s0 if e[8] != e[9] or j != i else 0  # 计算相对伸长率

            if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:
                new_break_bond.append((e[8], e[9], j, i))      # 新断键记录
                bond_flag[e[8], e[9], j, i] = 1            # 更新键标签
                new_count += 1  # 新增断键数
                flag = True     # 标记当前键断裂

                d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)  # 计算微模量张量
                ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 重新计算单元刚度矩阵
            #elif s > 0.7 * s_crit and bond_flag[e[8], e[9], j, i] == 0:
            #    label = 1
            #    flag_temp = True
    # 单元中存在断键
    if flag or flag_temp:
        if e[8] == e[9]:
            ke *= 0.5

        #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
        #                 2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
        #e_row_k = np.outer(e_p, np.ones(16)).flatten()
        #e_col_k = np.outer(np.ones(16), e_p).flatten()
        #e_val_k = ke.flatten()

        return ke, bond_flag, new_break_bond, new_count, label
    else:
        return None

def stiffness_upd_CE(kk, bond_flag, break_bond, count, dis, nodes, elements, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic,
                     nondamage, ele_flag, alpha):
    num = 0  # 本次迭代新产生的断键数量
    Label = 0

    new_crit_domain = list() # 新的发生断键的单元列表

    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    idx = 0
    for e in peri_elements:
        results = process_element(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic, nondamage)
        if results is not None:
            ke, bond_flag, new_break_bond, new_count, label= results
            #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
            #                 2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
            e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

            e_row_k = np.repeat(e_p, 16)
            e_col_k = np.tile(e_p, 16)
            #e_row_k = np.outer(e_p, np.ones(16)).flatten()
            #e_col_k = np.outer(np.ones(16), e_p).flatten()
            e_val_k = ke.flatten()

            break_bond.extend(new_break_bond)
            num += new_count
            count[0] += new_count

            Label += label

            end_idx = idx + 16 * 16
            row_k[idx:end_idx] = e_row_k
            col_k[idx:end_idx] = e_col_k
            val_k[idx:end_idx] = e_val_k
            idx = end_idx

            if ele_flag[e[8], 0] == 0:
                new_crit_domain.append(e[8])
                ele_flag[e[8], 0] = 1
                ele_flag[e[8], 1] = 1
                alpha[e[:4]] = 1
            if ele_flag[e[9], 0] == 0:
                new_crit_domain.append(e[9])
                ele_flag[e[9], 0] = 1
                ele_flag[e[9], 1] = 1
                alpha[e[4:8]] = 1

    if num > 0: # 表示有新的断键产生
        kk -= csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))
    #if Label > 0:
        ele_flag, alpha = damage_msh_KDTree(nodes, elements, new_crit_domain, ele_flag, alpha, 2.5 * delta, cra=[(42.0, 35.32692404888073, 58.0, 63.03973696998277)])

    return [kk, num, bond_flag, break_bond, count, ele_flag, alpha]


# ======================================================================================================================
'''
基于断键信息为离散单元更新刚度矩阵
'''
'''
def stiffness_upd_DE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    
    num = 0
    row_k = list()
    col_k = list()
    val_k = list()

    for k in range(0, peri_m):
        e = peri_elements[k]
        xy = np.array([nodes[e[0],0], nodes[e[0],1], nodes[e[1],0], nodes[e[1],1], nodes[e[2],0], nodes[e[2],1], nodes[e[3],0], nodes[e[3],1],
                       nodes[e[4],0], nodes[e[4],1], nodes[e[5],0], nodes[e[5],1], nodes[e[6],0], nodes[e[6],1], nodes[e[7],0], nodes[e[7],1]])
        uv = np.array([dis[e[0],0], dis[e[0],1], dis[e[1],0], dis[e[1],1], dis[e[2],0], dis[e[2],1], dis[e[3],0], dis[e[3],1],
                       dis[e[4],0], dis[e[4],1], dis[e[5],0], dis[e[5],1], dis[e[6],0], dis[e[6],1], dis[e[7],0], dis[e[7],1]])
        
        ke = np.zeros((16, 16))
        flag = False
        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]
                xi = dif_bond @ xy
                new_xi = dif_bond @ uv
                s0 = np.linalg.norm(xi)
                s1 = np.linalg.norm(new_xi)
                
                if e[8] == e[9]: # 如果两个离散单元为同一单元，则伸长量为0(不要求积分点相同)
                    s = 0
                else:
                    s = (s1 - s0) / s0

                if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:  
                    break_bond.append((e[8], e[9], j, i))
                    bond_flag[e[8], e[9], j, i] = 1
                    num += 1
                    count[0] += 1
                    flag = True

                    d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)   
                    ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  

        if flag: 
            if e[8] == e[9]:
                ke *= 0.5

            e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
                            2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
            e_row_k = np.repeat(e_p, 16).tolist()
            e_col_k = np.tile(e_p, 16).tolist()
            e_val_k = np.reshape(ke, (256)).tolist()

            row_k.extend(e_row_k)
            col_k.extend(e_col_k)
            val_k.extend(e_val_k)
        
    kk -= csr_matrix((val_k, (row_k, col_k)), shape = (2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape = (2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
'''
'''
def stiffness_upd_DE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    # kk：前一迭代步总刚；bond_flag：键标签，标记键是否断开；break_bond：断键列表，存储相应的质点对信息；count：记录断键总数；dis：变形后节点坐标；
    # nodes：原始节点坐标；peri_elements：近场单元；n：节点个数；peri_m：近场单元个数；dif：近场单元的形函数差矩阵；jac：Jacobi行列式；
    # h：网格尺寸；delta：近场范围尺寸；l：特征长度；a：微模量系数；s_crit：临界伸长率；gc：积分点；gn：积分点个数；bond_mic：单根键微模量值
    num = 0  # 本次迭代新产生的断键数量
    # 预估的最大条目数
    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    idx = 0
    for k in range(peri_m):  # 遍历所有近场单元
        e = peri_elements[k]  # 近场单元e_k
        # 近场单元原始节点坐标
        xy = nodes[e[:8], :2].flatten()  # 近场单元原始节点坐标
        uv = dis[e[:8], :].flatten()  # 变形后近场单元节点坐标

        # -------------- 计算单元刚度矩阵 ---------------
        # 注：如果近场单元中没有新的键发生断裂，则不需要再重新计算单刚，如果有新的断键产生，则需要重新计算相应的单刚
        ke = np.zeros((16, 16))  # 单元刚度矩阵
        flag = False  # 标签：标记键是否断开
        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
                xi = dif_bond @ xy  # 两积分点形成的键（相对位置矢量）
                new_xi = dif_bond @ uv  # 变形后的键（变形后的相对位置矢量）
                s0 = np.linalg.norm(xi)  # 变形前键长
                s1 = np.linalg.norm(new_xi)  # 变形后键长

                s = (s1 - s0) / s0 if e[8] != e[9]  else 0  # 计算相对伸长率

                # 如果变形后质点对之间的相对伸长率大于临界伸长率，则质点对之间的键发生断裂(之前未发生断裂，而是新的断键产生)，并重新计算单元刚度矩阵(用于之后更新总刚)
                if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:
                    break_bond.append((e[8], e[9], j, i))  # 将新出现的断键对应的质点对所在单元的索引及质点的局部索引存入断键列表中(break_bond列表元素为元组类型)
                    bond_flag[e[8], e[9], j, i] = 1  # 将键标签置为1，表示该键发生断裂
                    num += 1  # 新的断键数加一
                    count[0] += 1  # 断键总数加一
                    flag = True  # 表示当前质点对之间的键发生断裂

                    d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)  # 计算微模量张量
                    ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 键发生断裂，重新计算单元刚度矩阵

        # -------- 如果近场单元中产生新的断键，则根据重新计算的单刚更新总刚中相应的矩阵元素值 -------- #
        if flag:

            if e[8] == e[9]:
                ke *= 0.5

            #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1, # 第一个单元节点对应的位移分量全局索引
            #              2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])  # 第二个单元节点对应的位移分量全局索引
            e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

            e_row_k = np.repeat(e_p, 16)
            e_col_k = np.tile(e_p, 16)
            e_val_k = np.reshape(ke, (256))

            end_idx = idx + 16 * 16
            row_k[idx:end_idx] = e_row_k
            col_k[idx:end_idx] = e_col_k
            val_k[idx:end_idx] = e_val_k
            idx = end_idx

    # 遍历完所有近场单元后，对于产生新断键的近场单元，计算得到了新的单刚，基于这些单刚数据，更新总刚
    kk -= csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
'''

@jit(nopython=True)
def process_element_DE(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic):
    xy = nodes[e[:8], :2].flatten()  # 近场单元原始节点坐标
    uv = dis[e[:8], :].flatten()     # 变形后近场单元节点坐标

    ke = np.zeros((16, 16))  # 单元刚度矩阵
    flag = False             # 标签：标记键是否断开
    new_break_bond = list()
    new_count = 0

    for i in range(gn):
        for j in range(gn):
            dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵
            xi = dif_bond @ xy          # 变形前键的相对位置矢量
            new_xi = dif_bond @ uv      # 变形后的键的相对位置矢量
            s0 = np.linalg.norm(xi)     # 变形前键长
            s1 = np.linalg.norm(new_xi) # 变形后键长
            s = (s1 - s0) / s0 if e[8] != e[9]  else 0  # 计算相对伸长率

            if s > s_crit and bond_flag[e[8], e[9], j, i] == 0:
                new_break_bond.append((e[8], e[9], j, i))  # 新断键记录
                bond_flag[e[8], e[9], j, i] = 1            # 更新键标签
                new_count += 1  # 新增断键数
                flag = True     # 标记当前键断裂

                d = 0.5 * bond_mic(s0, h, delta, l, a) * np.outer(xi, xi)  # 计算微模量张量
                ke += np.transpose(dif_bond) @ d @ dif_bond * jac[e[8]][j] * jac[e[9]][i] * gc[j] * gc[i]  # 重新计算单元刚度矩阵

    if flag:
        if e[8] == e[9]:
            ke *= 0.5

        #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
        #                 2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
        #e_row_k = np.outer(e_p, np.ones(16)).flatten()
        #e_col_k = np.outer(np.ones(16), e_p).flatten()
        #e_val_k = ke.flatten()

        return ke, bond_flag, new_break_bond, new_count
    else:
        return None

def stiffness_upd_DE(kk, bond_flag, break_bond, count, dis, nodes, peri_elements, n, peri_m, dif, jac, h, delta, l, a, s_crit, gc, gn, bond_mic):
    num = 0  # 本次迭代新产生的断键数量

    max_entries = peri_m * 16 * 16

    # 预分配稀疏矩阵空间
    row_k = np.zeros(max_entries, dtype=int)
    col_k = np.zeros(max_entries, dtype=int)
    val_k = np.zeros(max_entries)

    idx = 0
    for e in peri_elements:
        results = process_element_DE(e, nodes, dis, dif, jac, gc, gn, bond_flag, s_crit, h, delta, l, a, bond_mic)
        if results is not None:
            ke, bond_flag, new_break_bond, new_count = results
            #e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,
            #                 2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1])
            e_p = np.concatenate([[2 * idx, 2 * idx + 1] for idx in e[:8]]).flatten()  # 获取全局索引

            e_row_k = np.repeat(e_p, 16)
            e_col_k = np.tile(e_p, 16)
            #e_row_k = np.outer(e_p, np.ones(16)).flatten()
            #e_col_k = np.outer(np.ones(16), e_p).flatten()
            e_val_k = ke.flatten()

            break_bond.extend(new_break_bond)
            num += new_count
            count[0] += new_count

            end_idx = idx + 16 * 16
            row_k[idx:end_idx] = e_row_k
            col_k[idx:end_idx] = e_col_k
            val_k[idx:end_idx] = e_val_k
            idx = end_idx

    kk -= csr_matrix((val_k, (row_k, col_k)), shape=(2 * n, 2 * n)) + csr_matrix((val_k, (col_k, row_k)), shape=(2 * n, 2 * n))

    return [kk, num, bond_flag, break_bond, count]
