'''
************************ 文件：mesh.py ************************
'''
import meshio
import numpy as np
from collections import namedtuple
import time
from scipy.spatial import KDTree
from collections import defaultdict
#from multiprocessing import Pool, cpu_count, Lock, Manager
import math
#from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
#import threading
#import os
#import itertools
from prepare import gauss_pot
from prepare import shape_fe
from prepare import differ_peri_fe
import matplotlib.pyplot as plt

'''
将网格信息输出为TecPlot可读的文件形式
'''
def save_mesh(nodes, elements):

    n0 = str(len(nodes)) #网格节点数
    m0 = str(len(elements)) #单元总数
    elements += 1

    f = open("data\\mesh\\mesh.dat", "w") # 创建网格数据文件.dat
    # ----------------------数据文件标准格式------------------------
    f.write("TITLE = Mesh\nVARIABLES = x, y\n"
            "ZONE N="+n0+", E="+m0+", F=FEPOINT, ET=QUADRILATERAL\n") #文件头
    for i in range(0, len(nodes)):  #节点信息
        f.write(str(nodes[i, 0]))
        f.write('  ')
        f.write(str(nodes[i, 1]))
        f.write('  ')
        f.write('\n')
    for i in range(0, len(elements)):  #单元信息
        f.write(str(int(elements[i, 0])))
        f.write('  ')
        f.write(str(int(elements[i, 1])))
        f.write('  ')
        f.write(str(int(elements[i, 2])))
        f.write('  ')
        f.write(str(int(elements[i, 3])))
        f.write('\n')
    f.close()


'''
读取并处理Gmsh生成的.msh网格文件
'''
def read_msh(control_point):

    mesh = meshio.read("data\\mesh\\mesh.msh") # 读取gmsh网格数据
    # print("mesh:",mesh)
    elements = mesh.cells_dict["quad"] # quad：获取四边形单元
    nodes = mesh.points # 获取网格节点
    m = len(elements) # 单元总数
    n = len(nodes)    # 节点总数
    #print("节点总数：",n)
    #print("单元总数",m)

    if len(control_point) != 0:
        
        de = list() # 创建空列表，用以存储作为控制点的网格节点索引
        for i in range(len(control_point)):
            x = control_point[i][0]
            y = control_point[i][1]
            for j in range(0, n): # 遍历所有节点，判断该节点是否为输入的控制点
               if x - 1e-10 < nodes[j, 0] < x + 1e-10:
                    if y - 1e-10 < nodes[j, 1] < y + 1e-10:
                        print("控制点", i, nodes[j, 0], nodes[j, 1])
                        de.append(j)
    
        de.sort() # 对网格节点索引从小到大进行排序
        for i in range(len(de) - 1, -1, -1):
            nodes = np.delete(nodes, de[i], axis=0) # 从节点数组中删除第de[i]行的节点，axis=0表示删除整行

        '''
        检查每个单元的每个节点索引是否在删除节点列表中。
        如果在该索引之后删除了节点，则将该单元的节点索引值减去相应的偏移量。
        这种偏移量是由之前删除的节点数量决定的，因此对于当前索引大于删除节点索引的单元，需要进行相应的调整
        '''
        for i in range(1, int(len(de))): #遍历被移除的节点
            for j in range(0, m): #遍历所有单元
                for k in range(0, 4): #遍历单元的每个节点索引
                    if de[i - 1] < elements[j, k] < de[i]:
                        elements[j, k] -= i

        '''
        检查每个单元的每个节点索引是否大于最后一个被删除节点的索引。
        如果是，则将该节点索引减去已删除节点的数量，以便保持索引的正确性
        '''
        for j in range(0, m):
            for k in range(0, 4):
                if elements[j, k] > de[-1]: # de[-1]表示列表最后一个元素
                    elements[j, k] -= len(de)

    np.savetxt("data\\mesh\\nodes.txt", nodes) #保存节点信息
    np.savetxt("data\\mesh\\elements.txt", elements) #保存单元信息

    save_mesh(nodes, elements)

    return 0


'''
统计一个节点属于几个有限单元
'''
def nodes_tager(elements, n, m):

    nodes_tag = np.zeros(n, dtype=int) # 节点标签，每个元素表示对应节点所属的单元个数
    for i in range(0, m): # 遍历所有单元
        nodes_tag[elements[i, :]] += 1
    
    return nodes_tag


'''
对指定区域的单元进行标记
'''
def elements_tager_zone(nodes, elements, a0, b0, a1, b1):
# (a0,b0)：单元的左下顶点；(a1,b1)：单元的右上顶点
    m = len(elements) # 单元总数
    elements_tag = np.zeros(m) # 单元标签，1表示单元被标记，0表示未被标记
    # 遍历所有单元
    for i in range(0, m):
        e = elements[i, :] # 第i个单元的节点索引
        x = np.sum(nodes[e, 0]) / 4 # 第i个单元中心点（重心）横坐标
        y = np.sum(nodes[e, 1]) / 4 # 第i个单元中心点（重心）纵坐标

        if a0 < x and x < a1:
            if b0 < y and y < b1:
                elements_tag[i] = 1
    
    return elements_tag


'''
将指定区域的连续有限单元转换为离散有限单元(单元总数不变)
'''
def mesh_reconfiguration(a0, b0, a1, b1):

    nodes = np.loadtxt("data\\mesh\\nodes.txt")       # 读取节点信息
    elements = np.loadtxt("data\\mesh\\elements.txt") # 读取单元信息
    elements = elements.astype(int)
    n = len(nodes)    # 节点总数
    m = len(elements) # 单元总数

    nodes_tag = nodes_tager(elements, n, m) # 节点标签：节点所属单元个数
    elements_tag = elements_tager_zone(nodes, elements, a0, b0, a1, b1) # 单元标签：单元是否被标记

    k = 0 # 记录新插入的节点数量
    nodes = nodes.tolist() # 将节点数组转换为列表类型
    nodes_tag = nodes_tag.tolist() # 将节点标签转换为列表类型
    '''
    遍历所有单元，对于被标记的单元i，如果其节点j在其他单元中被使用，
    则将该单元节点所属的单元数减一，即该节点不再属于被标记的单元
    将该节点复制并添加到nodes数组末尾作为新节点，定义该节点的标签和索引，并基于该节点定义新单元
    '''
    for i in range(0, m): # 遍历所有单元
        if elements_tag[i]: # 单元被标记
            for j in range(0, 4): # 遍历单元所有节点
                if nodes_tag[elements[i, j]] > 1: # 当前节点属于多个单元
                    nodes_tag[elements[i, j]] -= 1 # 节点对应标签减一，即所属单元数减一(不再属于当前离散单元)
                    nodes.append(nodes[elements[i, j]]) # 将节点复制并添加到nodes列表末尾作为新的节点(相当于插入了新的节点)
                    nodes_tag.append(1) # 将值1添加到nodes_tag列表的末尾，即将新添加的节点对应的标签记为1，表示该节点只在当前离散单元中使用，不属于其它单元
                    elements[i, j] = n + k # 基于新节点重新定义单元
                    k += 1 # 新插入的节点总数
    
    nodes = np.array(nodes)
    nodes_tag = np.array(nodes_tag)

    np.savetxt("data\\mesh\\nodes.txt", nodes)       # 保存新的节点信息
    np.savetxt("data\\mesh\\elements.txt", elements) # 保存新的单元信息

    save_mesh(nodes, elements) # 将新的网格信息输出为TecPlot可读的文件形式

    return 0

'''
记录施加强制位移的节点号（施加边界条件的节点）
'''
# 注意: 需要用户手动修改边界点的查找
def boundary():

    radius = 50
    bou_length= 18
    angle = math.asin((bou_length / 2) / radius)
    height = radius * np.cos(angle)

    nodes = np.loadtxt("data\\mesh\\nodes.txt")
    
    bou_u = list() # 创建空列表，存储上边界节点
    bou_d = list() # 创建空列表，存储下边界节点
    bou_l = list() # 创建空列表，存储左边界节点
    bou_r = list() # 创建空列表，存储右边界节点
    for i in range(0, len(nodes)):
        if nodes[i, 1] > 2*height-6 and nodes[i, 0] > radius-4 and nodes[i, 0] < radius+4:
            bou_u.append(i)
        if nodes[i, 1] < 6 and nodes[i, 0] > radius-4 and nodes[i, 0] < radius+4:
            bou_d.append(i)
        if nodes[i, 0] < 10:
            bou_l.append(i)
        if nodes[i, 0] > 90:
            bou_r.append(i)
    # 存储边界点
    np.savetxt("data\\mesh\\bou_u.txt", bou_u)
    np.savetxt("data\\mesh\\bou_d.txt", bou_d)
    np.savetxt("data\\mesh\\bou_l.txt", bou_l)
    np.savetxt("data\\mesh\\bou_r.txt", bou_r)

    return 0


'''
判断两条线段是否相交
'''
# 如果两个线段在x和y方向上的投影区间有交集，并且它们在对应方向上的向量叉乘结果都小于0，
# 则说明两条线段相交，返回True；否则，返回False
def judge_crack(x0, y0, x1, y1, a0, b0, a1, b1):
# (x0,y0),(x1,y1)表示第一条线段的端点
# (a0,b0),(a1,b1)表示另一条线段的端点
    x_min = min(x0, x1)
    x_max = x0 + x1 - x_min
    y_min = min(y0, y1)
    y_max = y0 + y1 - y_min
    a_min = min(a0, a1)
    a_max = a0 + a1 - a_min
    b_min = min(b0, b1)
    b_max = b0 + b1 - b_min
    c_x_min = max(x_min, a_min)
    c_x_max = min(x_max, a_max)
    c_y_min = max(y_min, b_min)
    c_y_max = min(y_max, b_max)

    line_ab = (a1 - a0, b1 - b0)
    line_xy = (x1 - x0, y1 - y0)
    p_ab = np.cross((x0 - a0, y0 - b0), line_ab) * np.cross((x1 - a0, y1 - b0), line_ab)
    p_xy = np.cross((a0 - x0, b0 - y0), line_xy) * np.cross((a1 - x0, b1 - y0), line_xy)

    flag = False
    if c_x_min > c_x_max or c_y_min > c_y_max:  
        flag = False  
    elif p_ab < 0 and p_xy < 0: # 两条线段相交
        flag = True  
    
    return flag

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
生成近场单元网格
'''
def dist_periFEM(e0, e1, nodes):
    dist = []
    x = nodes[e1, 0]
    y = nodes[e1, 1]
    for i in e0:
        nodes_x = nodes[i, 0]
        nodes_y = nodes[i, 1]
        d = [np.sqrt((nodes_x-x[j])**2+(nodes_y-y[j])**2) for j in range(len(e1))]
        dist.append(min(d))
    return min(dist)

def peri_msh(delta, cra):
# delta: 近场范围尺寸
# cra: 预置裂纹的端点坐标
    nodes = np.loadtxt("data\\mesh\\nodes.txt")
    elements = np.loadtxt("data\\mesh\\elements.txt")
    elements = elements.astype(int)

    peri_elements = list() # 存储近场单元：每个近场单元由两个有限单元组成，列表每行包含两个单元的节点索引以及单元索引
    nodes_x = nodes[:, 0] # 节点横坐标
    nodes_y = nodes[:, 1] # 节点纵坐标
    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    for i in range(0, len(elements)): # 遍历所有单元
        e0 = elements[i].tolist() # 单元i所有节点的索引
        # 计算单元i的重心坐标
        x0, y0 = centroids[i]

        for j in range(i, len(elements)): # 从单元i开始遍历单元列表
            e1 = elements[j].tolist() # 单元j所有节点的索引
            # 计算单元j的重心坐标
            x1, y1 = centroids[j]

            d = max(abs(x1 - x0), abs(y1 - y0))
            #d = dist_periFEM(e0, e1, nodes)
            if d <= 1.01*delta:
                '''
                flag = []
                for k in range(0, len(cra)): # 遍历裂纹的所有端点
                    flag.append(judge_crack(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]))'''
                flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in
                        range(len(cra))]
                if True not in flag: # 如果单元i和j在近场范围内且没有跨越任何裂纹，则两单元组成一个近场单元
                    peri_elements.append(e1 + e0 + [j] + [i])

    np.savetxt("data\\mesh\\peri_elements.txt", peri_elements) #保存近场单元

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))
    
    return 0

# 定义 Point 和 Rectangle 结构
Point = namedtuple('Point', ['x', 'y', 'index'])
Rectangle = namedtuple('Rectangle', ['x', 'y', 'w', 'h'])

class Quadtree:
    def __init__(self, boundary, capacity):
        self.boundary = boundary  # 矩形边界
        self.capacity = capacity  # 四叉树节点的最大容量
        self.points = []  # 存储点
        self.divided = False  # 是否已细分

    def subdivide(self):
        x, y, w, h = self.boundary
        nw = (x - w / 2, y - h / 2, w / 2, h / 2)
        ne = (x + w / 2, y - h / 2, w / 2, h / 2)
        sw = (x - w / 2, y + h / 2, w / 2, h / 2)
        se = (x + w / 2, y + h / 2, w / 2, h / 2)
        self.northwest = Quadtree(nw, self.capacity)
        self.northeast = Quadtree(ne, self.capacity)
        self.southwest = Quadtree(sw, self.capacity)
        self.southeast = Quadtree(se, self.capacity)
        self.divided = True

    def insert(self, point):
        if not self._contains(self.boundary, point):
            return False

        if len(self.points) < self.capacity:
            self.points.append(point)
            return True
        else:
            if not self.divided:
                self.subdivide()

            if self.northwest.insert(point):
                return True
            elif self.northeast.insert(point):
                return True
            elif self.southwest.insert(point):
                return True
            elif self.southeast.insert(point):
                return True

    def query(self, range_rect, found):
        if not self._intersects(self.boundary, range_rect):
            return found
        else:
            for p in self.points:
                if self._contains(range_rect, p):
                    found.append(p)
            if self.divided:
                self.northwest.query(range_rect, found)
                self.northeast.query(range_rect, found)
                self.southwest.query(range_rect, found)
                self.southeast.query(range_rect, found)
        return found

    def _contains(self, boundary, point):
        x, y, w, h = boundary
        return (x - w <= point.x <= x + w and y - h <= point.y <= y + h)

    def _intersects(self, boundary, range_rect):
        x, y, w, h = boundary
        rx, ry, rw, rh = range_rect
        return not (rx - rw >= x + w or rx + rw <= x - w or ry - rh >= y + h or ry + rh <= y - h)

def peri_msh_Quadtree(nodes, elements, delta, cra):

    elements = elements.astype(int)

    peri_elements = list()
    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    min_x, max_x = np.min(nodes_x), np.max(nodes_x)
    min_y, max_y = np.min(nodes_y), np.max(nodes_y)

    boundary = Rectangle(min_x, min_y, max_x - min_x, max_y - min_y)
    qt = Quadtree(boundary, 4)

    for i, (x, y) in enumerate(centroids):
        qt.insert(Point(x, y, i))

    for i in range(len(elements)):
        e0 = elements[i].tolist()
        x0, y0 = centroids[i]

        range_rect = Rectangle(x0, y0, 1.01 * delta, 1.01 * delta)
        candidates = qt.query(range_rect, [])

        for point in candidates:
            j = point.index
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in
                    range(len(cra))]
            if True not in flag:
                peri_elements.append(e1 + e0 + [j] + [i])

    np.savetxt("data\\mesh\\peri_elements.txt", peri_elements)  # 保存近场单元

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def get_bucket(x, y, bucket_size):
    return (int(x // bucket_size), int(y // bucket_size))

def peri_msh_bucket(nodes, elements, delta, cra):

    elements = elements.astype(int)

    peri_elements = list()
    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    # 确定桶的大小
    bucket_size = 1.01*delta

    # 创建桶结构
    buckets = defaultdict(list)
    for i, (x, y) in enumerate(centroids):
        bucket = get_bucket(x, y, bucket_size)
        buckets[bucket].append(i)

    for i, (x0, y0) in enumerate(centroids):
        e0 = elements[i].tolist()
        bucket = get_bucket(x0, y0, bucket_size)

        # 获取当前桶及其相邻桶内的所有单元
        nearby_buckets = [
            (bucket[0] + dx, bucket[1] + dy)
            for dx in [-1, 0, 1]
            for dy in [-1, 0, 1]
        ]

        nearby_elements = []
        for b in nearby_buckets:
            nearby_elements.extend(buckets[b])

        nearby_elements.sort()
        for j in nearby_elements:
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            d = max(abs(x1 - x0), abs(y1 - y0))
            if d <= 1.01 * delta:
                flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
                if True not in flag:
                    peri_elements.append(e1 + e0 + [j] + [i])

    #peri_elements = bond_check(nodes, peri_elements, delta, gn=4)
    np.savetxt("data\\mesh\\peri_elements.txt", peri_elements)  # 保存近场单元

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def peri_msh_KDTree(nodes, elements, delta, cra):

    elements = elements.astype(int)

    peri_elements = list()
    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    # 构建 KD-Tree：将所有单元的重心构建成KD树
    tree = KDTree(centroids)

    for i in range(len(elements)):
        e0 = elements[i].tolist()
        x0, y0 = centroids[i]

        # 使用 KD-Tree 进行范围查询：找到所有在给定半径内的单元索引(并排序)
        indices = tree.query_ball_point([x0, y0], 1.01*delta, p=math.inf, return_sorted=True)

        for j in indices:
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
            if True not in flag:
                peri_elements.append(e1 + e0 + [j] + [i])

    np.savetxt("data\\mesh\\peri_elements.txt", peri_elements)  # 保存近场单元

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def bond_check(nodes, peri_elements, delta, gn):
    l = list()
    s = list()
    peri_m = len(peri_elements)
    print(peri_m)
    temp = gauss_pot(gn)  # 生成高斯积分点及权重系数
    gp = temp[0]  # 积分点
    sha = shape_fe(gp, gn)  # 形函数矩阵
    dif = differ_peri_fe(sha, gn)  # 近场单元形函数差矩阵
    for k in range(0, peri_m):
        e = peri_elements[k]
        xy = np.array([nodes[e[0], 0], nodes[e[0], 1], nodes[e[1], 0], nodes[e[1], 1], nodes[e[2], 0], nodes[e[2], 1], nodes[e[3], 0], nodes[e[3], 1],  # 单元e_j节点坐标
                       nodes[e[4], 0], nodes[e[4], 1], nodes[e[5], 0], nodes[e[5], 1], nodes[e[6], 0], nodes[e[6], 1], nodes[e[7], 0], nodes[e[7], 1]])  # 单元e_i节点坐标

        flag = False
        for i in range(0, gn):
            for j in range(0, gn):
                dif_bond = dif[j + i * gn]  # 单根键的形函数差矩阵（即两积分点之间的形函数差矩阵）
                xi = dif_bond @ xy  # 两积分点形成的键（相对位置矢量）
                s0 = np.linalg.norm(xi)  # 键长
                s.append(s0)
                #print(s0)
                if s0 <= delta:
                    flag = True
                    l.append(k)
                    break
            if flag: break

    peri_elements = np.array(peri_elements)
    peri_ele = peri_elements[l]
    return  peri_ele

def Non_damage(nodes, elements, domain):
    eps = 10 ** (-10)
    nondamage = list()
    for d in domain:
        x1, y1, x2, y2 = d[0], d[1], d[2], d[3]
        x_min = min(x1, x2)
        x_max = max(x1, x2)
        y_min = min(y1, y2)
        y_max = max(y1, y2)
        for m in range(0, len(elements)):
            e = elements[m].astype(int)
            flag = True
            for i in e:
                if nodes[i, 0] < x_min - eps or nodes[i, 0] > x_max + eps or nodes[i, 1] < y_min - eps or nodes[i, 1] > y_max + eps:
                    flag = False

            if flag:
                nondamage.append(m)

    np.savetxt("data\\mesh\\nondamage.txt", nondamage)

    return  0

def rotate_point(x, y, angle):
    angle = np.radians(angle)
    # 旋转矩阵
    rotation_matrix = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]
    ])
    # 旋转
    rotated_point = np.dot(rotation_matrix, np.array([x, y]))
    return rotated_point


def rotate_line_segment(mx, my, x, y, angle):

    # 将端点坐标平移到中点为原点
    ax, ay = x - mx, y - my

    # 旋转端点
    a_rotated = rotate_point(ax, ay, angle)

    # 将坐标平移回原位置
    ax_new, ay_new = a_rotated[0] + mx, a_rotated[1] + my

    return ax_new, ay_new

if __name__ == "__main__":
    radius = 50
    bou_length, bou_height = 18, 6
    crack_length, crack_width, crack_angle = 32, 2, 60

    angle = math.asin((bou_length / 2) / radius)
    height = radius * np.cos(angle)

    x1, y1 = rotate_line_segment(radius, height, radius+crack_length/2-crack_width/2, height, crack_angle)
    x2, y2 = rotate_line_segment(radius, height, radius - crack_length / 2 + crack_width / 2, height, crack_angle)

    read_msh([(radius, height), (x1, y1), (x2, y2)]) # 读取网格

    #mesh_reconfiguration(0, 0, 1, 1)                # 离散元求解

    nodes = np.loadtxt("data\\mesh\\nodes.txt")
    elements = np.loadtxt("data\\mesh\\elements.txt")

    boundary()                                          # 记录施加强制位移边界条件的节点（边界节点）

    xx1, yy1 = rotate_line_segment(radius, height, radius-crack_length/2, height, crack_angle)
    xx2, yy2 = rotate_line_segment(radius, height, radius+crack_length/2, height, crack_angle)
    print(xx1, yy1, xx2, yy2)

    Non_damage(nodes, elements, domain=[(50, 0, 60, 10), (40, 90, 50, 100)])

    h = 0.9583303196384726
    start_time = time.perf_counter()
    peri_msh_KDTree(nodes, elements, delta=3*h, cra=[(xx1, yy1, xx2, yy2)])     # 生成近场单元
    end_time = time.perf_counter()
    print('生成近场单元计算时间：', end_time-start_time)


    print(np.sqrt((x1-x2)**2+(y1-y2)**2), np.sqrt((xx1-xx2)**2+(yy1-yy2)**2))
