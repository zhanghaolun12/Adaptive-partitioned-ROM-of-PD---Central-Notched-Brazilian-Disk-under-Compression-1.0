import meshio
import numpy as np
from collections import namedtuple, defaultdict, Counter
import time
import timeit
from scipy.spatial import KDTree
from multiprocessing import Pool, cpu_count, Lock, Manager
import math
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import threading
import sys
import itertools
from prepare import gauss_pot
from prepare import shape_fe
from prepare import differ_peri_fe
from joblib import Parallel, delayed


def save_mesh():
    mesh = meshio.read("data\\mesh\\mesh.msh")  # 读取gmsh网格数据
    # print("mesh:",mesh)
    elements = mesh.cells_dict["quad"]  # quad：获取四边形单元
    nodes = mesh.points  # 获取网格节点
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
    mesh = meshio.read("data\\mesh\\mesh.msh")  # 读取gmsh网格数据
    # print("mesh:",mesh)
    elements = mesh.cells_dict["quad"]  # quad：获取四边形单元
    nodes = mesh.points  # 获取网格节点
    m = len(elements)  # 单元总数
    n = len(nodes)  # 节点总数
    # print("节点总数：",n)
    # print("单元总数",m)

    if len(control_point) != 0:

        de = list()  # 创建空列表，用以存储作为控制点的网格节点索引
        for i in range(len(control_point)):
            x = control_point[i][0]
            y = control_point[i][1]
            for j in range(0, n):  # 遍历所有节点，判断该节点是否为输入的控制点
                if x - 1e-10 < nodes[j, 0] < x + 1e-10:
                    if y - 1e-10 < nodes[j, 1] < y + 1e-10:
                        print("控制点", i, nodes[j, 0], nodes[j, 1])
                        de.append(j)

        de.sort()  # 对网格节点索引从小到大进行排序
        for i in range(len(de) - 1, -1, -1):
            nodes = np.delete(nodes, de[i], axis=0)  # 从节点数组中删除第de[i]行的节点，axis=0表示删除整行

        '''
        检查每个单元的每个节点索引是否在删除节点列表中。
        如果在该索引之后删除了节点，则将该单元的节点索引值减去相应的偏移量。
        这种偏移量是由之前删除的节点数量决定的，因此对于当前索引大于删除节点索引的单元，需要进行相应的调整
        '''
        for i in range(1, int(len(de))):  # 遍历被移除的节点
            for j in range(0, m):  # 遍历所有单元
                for k in range(0, 4):  # 遍历单元的每个节点索引
                    if de[i - 1] < elements[j, k] < de[i]:
                        elements[j, k] -= i

        '''
        检查每个单元的每个节点索引是否大于最后一个被删除节点的索引。
        如果是，则将该节点索引减去已删除节点的数量，以便保持索引的正确性
        '''
        for j in range(0, m):
            for k in range(0, 4):
                if elements[j, k] > de[-1]:  # de[-1]表示列表最后一个元素
                    elements[j, k] -= len(de)

    np.savetxt("data\\mesh\\nodes.txt", nodes)  # 保存节点信息
    np.savetxt("data\\mesh\\elements.txt", elements)  # 保存单元信息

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
    elif p_ab < 0 and p_xy < 0:  # 两条线段相交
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

def peri_msh1(nodes, elements, delta, cra):
    # delta: 近场范围尺寸
    # cra: 预置裂纹的端点坐标
    elements = elements.astype(int)

    peri_elements = list()  # 存储近场单元：每个近场单元由两个有限单元组成，列表每行包含两个单元的节点索引以及单元索引
    nodes_x = nodes[:, 0]  # 节点横坐标
    nodes_y = nodes[:, 1]  # 节点纵坐标

    for i in range(0, len(elements)):  # 遍历所有单元
        e0 = elements[i].tolist()  # 单元i所有节点的索引
        # 计算单元i的重心坐标
        x0 = np.mean(nodes_x[e0])
        y0 = np.mean(nodes_y[e0])

        for j in range(i, len(elements)):  # 从单元i开始遍历单元列表
            e1 = elements[j].tolist()  # 单元j所有节点的索引
            # 计算单元j的重心坐标
            x1 = np.mean(nodes_x[e1])
            y1 = np.mean(nodes_y[e1])

            d = max(abs(x1 - x0), abs(y1 - y0))
            #d = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            #d = dist_periFEM(e0, e1, nodes)
            if d <= 1.01*delta:
                flag = []
                for k in range(0, len(cra)): # 遍历裂纹的所有端点
                    flag.append(judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]))
                if True not in flag:  # 如果单元i和j在近场范围内且没有跨越任何裂纹，则两单元组成一个近场单元
                    peri_elements.append(e1 + e0 + [j] + [i])

            j += 1
        i += 1
    #np.savetxt("data\\mesh\\peri_elements.txt", peri_elements)  # 保存近场单元
    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

#-----------------------------------------------------------------------------------------------------------------------
'''
矢量化运算
'''
def peri_msh2(nodes, elements, delta, cra):
    # delta: 近场范围尺寸
    # cra: 预置裂纹的端点坐标
    elements = elements.astype(int)

    peri_elements = list()  # 存储近场单元：每个近场单元由两个有限单元组成，列表每行包含两个单元的节点索引以及单元索引
    nodes_x = nodes[:, 0]  # 节点横坐标
    nodes_y = nodes[:, 1]  # 节点纵坐标
    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    for i in range(0, len(elements)):  # 遍历所有单元
        e0 = elements[i].tolist()  # 单元i所有节点的索引
        x0, y0 = centroids[i]

        for j in range(i, len(elements)):  # 从单元i开始遍历单元列表
            e1 = elements[j].tolist()  # 单元j所有节点的索引
            # 计算单元j的重心坐标
            x1, y1 = centroids[j]

            d = max(abs(x1 - x0), abs(y1 - y0))
            if d <= 1.01 * delta:
                flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in
                        range(len(cra))]
                if True not in flag:  # 如果单元i和j在近场范围内且没有跨越任何裂纹，则两单元组成一个近场单元
                    peri_elements.append(e1 + e0 + [j] + [i])

    #peri_elements=bond_check(nodes, peri_elements, delta, 4)
    #np.savetxt("data\\mesh\\peri_elements.txt", peri_elements)  # 保存近场单元
    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

#-----------------------------------------------------------------------------------------------------------------------
'''
四叉树搜索
'''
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

def peri_msh3(nodes, elements, delta, cra):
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
    #k = list()
    for i in range(len(elements)):
        e0 = elements[i].tolist()
        x0, y0 = centroids[i]

        range_rect = Rectangle(x0, y0, 1.01 * delta, 1.01 * delta)
        candidates = qt.query(range_rect, [])

        #k.append(len(candidates))

        for point in candidates:
            j = point.index
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            #d = max(abs(x1 - x0), abs(y1 - y0))
            #if d <= 1.01 * delta:
            flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in
                    range(len(cra))]
            if True not in flag:
                peri_elements.append(e1 + e0 + [j] + [i])

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))
    #print(math.ceil(np.mean(k)))

    return 0

#-----------------------------------------------------------------------------------------------------------------------
'''
并行四叉树
'''
def process_element(i, centroids, elements, qt, delta, cra):
    peri_elements = []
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

        flag = [judge_crack(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
        if True not in flag:
            peri_elements.append(e1 + e0 + [j] + [i])

    return peri_elements

def peri_msh3_para(nodes, elements, delta, cra, num_workers=8):
    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    min_x, max_x = np.min(nodes_x), np.max(nodes_x)
    min_y, max_y = np.min(nodes_y), np.max(nodes_y)

    boundary = Rectangle(min_x, min_y, max_x - min_x, max_y - min_y)
    qt = Quadtree(boundary, 4)

    for i, (x, y) in enumerate(centroids):
        qt.insert(Point(x, y, i))

    peri_elements = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_element, i, centroids, elements, qt, delta, cra) for i in
                   range(len(elements))]

        for future in as_completed(futures):
            peri_elements.extend(future.result())

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def peri_msh3_para2(nodes, elements, delta, cra, num_workers=8):
    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    min_x, max_x = np.min(nodes_x), np.max(nodes_x)
    min_y, max_y = np.min(nodes_y), np.max(nodes_y)

    boundary = Rectangle(min_x, min_y, max_x - min_x, max_y - min_y)
    qt = Quadtree(boundary, 4)

    for i, (x, y) in enumerate(centroids):
        qt.insert(Point(x, y, i))

    peri_elements = []

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_element, i, centroids, elements, qt, delta, cra) for i in
                   range(len(elements))]

        for future in as_completed(futures):
            peri_elements.extend(future.result())

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def process_element2(i, centroids, elements, qt, delta, cra, peri_elements_lock, peri_elements):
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

        flag = [judge_crack(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
        if True not in flag:
            with peri_elements_lock:
                peri_elements.append(e1 + e0 + [j] + [i])

def peri_msh3_para3(nodes, elements, delta, cra):
    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    min_x, max_x = np.min(nodes_x), np.max(nodes_x)
    min_y, max_y = np.min(nodes_y), np.max(nodes_y)

    boundary = Rectangle(min_x, min_y, max_x - min_x, max_y - min_y)
    qt = Quadtree(boundary, 4)

    for i, (x, y) in enumerate(centroids):
        qt.insert(Point(x, y, i))

    peri_elements = []
    peri_elements_lock = threading.Lock()

    threads = []
    for i in range(len(elements)):
        thread = threading.Thread(target=process_element2, args=(i, centroids, elements, qt, delta, cra, peri_elements_lock, peri_elements))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def process_element3(args):
    i, centroids, elements, qt, delta, cra = args
    peri_elements = []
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

        flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
        if True not in flag:
            peri_elements.append(e1 + e0 + [j] + [i])

    return peri_elements

def peri_msh3_para4(nodes, elements, delta, cra):

    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    min_x, max_x = np.min(nodes_x), np.max(nodes_x)
    min_y, max_y = np.min(nodes_y), np.max(nodes_y)

    boundary = Rectangle(min_x, min_y, max_x - min_x, max_y - min_y)
    qt = Quadtree(boundary, 4)

    for i, (x, y) in enumerate(centroids):
        qt.insert(Point(x, y, i))

    peri_elements = []

    num_workers = min(cpu_count(), len(elements))

    with Pool(processes=4) as pool:
        args = [(i, centroids, elements, qt, delta, cra) for i in range(len(elements))]
        results = pool.map(process_element3, args)

    for result in results:
        peri_elements.extend(result)

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0
#-----------------------------------------------------------------------------------------------------------------------
'''
KDTree搜索
'''
def peri_msh4(nodes, elements, delta, cra):

    elements = elements.astype(int)

    peri_elements = list()

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    # 计算所有单元的重心
    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    # 构建 KD-Tree：将所有单元的重心构建成KD树
    tree = KDTree(centroids)

    #k = list()

    for i in range(len(elements)):
        e0 = elements[i].tolist()
        x0, y0 = centroids[i]

        # 使用 KD-Tree 进行范围查询：找到所有在给定范围内的单元索引
        indices = tree.query_ball_point([x0, y0], 1.01*delta, p=math.inf, return_sorted=True)
        #k.append(len(indices))

        for j in indices:
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
            if True not in flag:
                peri_elements.append(e1 + e0 + [j] + [i])

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))
    #print(math.ceil(np.mean(k)))

    return 0

'''
并行KDTree算法
'''
def check_elements(i, centroids, elements, tree, delta, cra):
    peri_elements = list()
    e0 = elements[i].tolist()
    x0, y0 = centroids[i]

    #tree = KDTree(tree_data)
    indices = tree.query_ball_point([x0, y0], r=delta * 1.01, p=math.inf, return_sorted=True)
    for j in indices:
        if j < i:
            continue
        e1 = elements[j].tolist()
        x1, y1 = centroids[j]

        flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
        if True not in flag:
            peri_elements.append(e1 + e0 + [j] + [i])
    return peri_elements

def peri_msh4_para(nodes, elements, delta, cra):

    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    tree = KDTree(centroids)

    num_cores = 8  # 设置并行核心数，根据系统性能和任务需求调整

    # 使用 joblib 并行处理每个单元
    results = Parallel(n_jobs=num_cores)(
        delayed(check_elements)(i, centroids, elements, tree, delta, cra) for i in range(len(elements)))

    # 合并结果
    peri_elements = [item for sublist in results for item in sublist]

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0


def peri_msh4_para2(nodes, elements, delta, cra, num_workers=8):

    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    tree = KDTree(centroids)

    peri_elements = []
    # 多线程并行计算
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(check_elements, i, centroids, elements, tree, delta, cra) for i in range(len(elements))]
        for future in as_completed(futures):
            try:
                peri_elements.extend(future.result())
            except Exception as e:
                print(f"任务执行时出错: {e}")

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def check_elements2(i, centroids, elements, tree, delta, cra, peri_elements_lock, result_list):
    peri_elements = list()
    e0 = elements[i].tolist()
    x0, y0 = centroids[i]

    indices = tree.query_ball_point([x0, y0], r=delta * 1.01, p=math.inf, return_sorted=True)
    for j in indices:
        if j < i:
            continue
        e1 = elements[j].tolist()
        x1, y1 = centroids[j]

        flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
        if True not in flag:
            peri_elements.append(e1 + e0 + [j] + [i])

    # 将结果添加到共享列表
    with peri_elements_lock:
        result_list.extend(peri_elements)

def peri_msh4_para3(nodes, elements, delta, cra):

    elements = elements.astype(int)

    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])

    tree = KDTree(centroids)

    peri_elements_lock = threading.Lock()  # 创建一个锁对象用于控制对共享资源的访问
    result_list = []  # 创建一个共享的结果列表

    # 创建并启动线程
    threads = []
    for i in range(len(elements)):
        t = threading.Thread(target=check_elements2, args=(i, centroids, elements, tree, delta, cra, peri_elements_lock, result_list))
        t.start()
        threads.append(t)

    # 等待所有线程执行完成
    for t in threads:
        t.join()

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(result_list))

    return 0

def peri_msh4_para4(nodes, elements, delta, cra, num_workers=8):

    elements = elements.astype(int)
    nodes_x = nodes[:, 0]
    nodes_y = nodes[:, 1]

    centroids = np.array([(np.mean(nodes_x[e]), np.mean(nodes_y[e])) for e in elements])
    tree = KDTree(centroids)

    manager = Manager()
    return_list = manager.list()
    lock = manager.Lock()

    with Pool(processes=num_workers) as pool:
        for i in range(len(elements)):
            pool.apply_async(check_elements2, args=(i, centroids, elements, tree, delta, cra, lock, return_list))

        pool.close()
        pool.join()

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(return_list))

    return
#-----------------------------------------------------------------------------------------------------------------------
'''
桶结构搜索
'''
def get_bucket(x, y, bucket_size):
    return (int(x // bucket_size), int(y // bucket_size))

def peri_msh5(nodes, elements, delta, cra):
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

    #k = list()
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
        #k.append(len(nearby_elements))

        for j in nearby_elements:
            if j < i:
                continue

            e1 = elements[j].tolist()
            x1, y1 = centroids[j]

            d = max(abs(x1 - x0), abs(y1 - y0))
            if d <= 1.01 * delta:
                flag = [judge_crack2(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in
                        range(len(cra))]
                if True not in flag:
                    peri_elements.append(e1 + e0 + [j] + [i])

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))
    #print(math.ceil(np.mean(k)))

    return 0

'''
并行化桶结构
'''
def process_element_bucket(i, centroids, elements, bucket_size, buckets, delta, cra):
    x0, y0 = centroids[i]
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

    peri_elements = []
    for j in nearby_elements:
        if j < i:
            continue

        e1 = elements[j].tolist()
        x1, y1 = centroids[j]

        d = max(abs(x1 - x0), abs(y1 - y0))
        if d <= 1.01 * delta:
            flag = [judge_crack(x0, y0, x1, y1, cra[k][0], cra[k][1], cra[k][2], cra[k][3]) for k in range(len(cra))]
            if True not in flag:
                peri_elements.append(e1 + e0 + [j] + [i])

    return peri_elements


def peri_msh5_para(nodes, elements, delta, cra, num_workers=8):

    elements = elements.astype(int)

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

    results = Parallel(n_jobs=num_workers)(
        delayed(process_element_bucket)(i, centroids, elements, bucket_size, buckets, delta, cra) for i in
        range(len(centroids))
    )

    peri_elements = [item for sublist in results for item in sublist]

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def peri_msh5_para2(nodes, elements, delta, cra, num_workers=8):

    elements = elements.astype(int)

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

    peri_elements = []

    # 使用ThreadPoolExecutor进行并行化处理
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 提交任务
        futures = [executor.submit(process_element_bucket, i, centroids, elements, bucket_size, buckets, delta, cra) for i in
                   range(len(centroids))]

        # 收集结果
        for future in as_completed(futures):
            peri_elements.extend(future.result())

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0

def process_element_bucket2(args):
    i, centroids, elements, bucket_size, buckets, delta, cra = args
    x0, y0 = centroids[i]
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

    peri_elements = []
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

    return peri_elements

def peri_msh5_para3(nodes, elements, delta, cra):

    elements = elements.astype(int)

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

    # 使用多进程并行化处理
    with Pool(processes=8) as pool:
        results = pool.map(process_element_bucket2, [(i, centroids, elements, bucket_size, buckets, delta, cra) for i in range(len(centroids))])

    # 合并所有结果
    peri_elements = list(itertools.chain.from_iterable(results))

    print("网格节点数：", len(nodes))
    print("有限单元数：", len(elements))
    print("近场有限单元数：", len(peri_elements))

    return 0


#-----------------------------------------------------------------------------------------------------------------------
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

#-----------------------------------------------------------------------------------------------------------------------


if __name__ == "__main__":
    read_msh([])

    nodes = np.loadtxt("data\\mesh\\nodes.txt")
    elements = np.loadtxt("data\\mesh\\elements.txt")

    #save_mesh()

    #h = 1/120

    #delta = 3 * h
    delta = 0.1

    #print('穷举法')
    #start_time1 = time.perf_counter()
    #peri_msh1(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time1 = time.perf_counter()
    #print('运行时间：', end_time1 - start_time1, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh1(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=5)
    #print('运行时间：', elapsed_time / 5)
    
    #print('向量化运算')
    #start_time2 = time.perf_counter()
    #peri_msh2(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time2 = time.perf_counter()
    #print('运行时间：', end_time2 - start_time2, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh2(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=6)
    #print('运行时间：', elapsed_time / 6, '\n')


    #print('四叉树搜索')
    #start_time3 = time.perf_counter()
    #peri_msh3(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time3 = time.perf_counter()
    #print('运行时间：', end_time3 - start_time3, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh3(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')


    #print('并行四叉树')
    #start_time = time.perf_counter()
    #peri_msh3_para4(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time = time.perf_counter()
    #print('运行时间：', end_time - start_time, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh3_para4(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')


    #print('KDTree搜索')
    #start_time4 = time.perf_counter()
    #peri_msh4(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time4 = time.perf_counter()
    #print('运行时间：', end_time4 - start_time4, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh4(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')


    print('并行KDTree')
    start_time6 = time.perf_counter()
    peri_msh4_para(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    end_time6 = time.perf_counter()
    print('运行时间：', end_time6 - start_time6, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh4_para(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')


    #print('桶结构搜索')
    #start_time = time.perf_counter()
    #peri_msh5(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time = time.perf_counter()
    #print('运行时间：', end_time - start_time, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh5(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')


    #print('并行桶结构')
    #start_time = time.time()
    peri_msh5_para3(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)])
    #end_time = time.time()
    #print('运行时间：', end_time - start_time, '\n')
    #elapsed_time = timeit.timeit(lambda: peri_msh5_para3(nodes, elements, delta, cra=[(0, 0.5, 0.5, 0.5)]), number=10)
    #print('运行时间：', elapsed_time / 10, '\n')




