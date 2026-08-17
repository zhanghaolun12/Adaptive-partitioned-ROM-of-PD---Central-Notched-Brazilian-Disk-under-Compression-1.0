#生成四边形网格
import gmsh
import meshio
import numpy as np
import math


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


gmsh.initialize()  # 初始化
gmsh.model.add("data\\mesh\\mesh.msh")  # 创建模型


# ============================ Central Notched Brazilian Disk under Compression ======================================
h = 1
radius = 50
bou_length, bou_height = 18, 6
crack_length, crack_width, crack_angle = 32, 2, 60

angle = math.asin((bou_length/2)/radius)
height = radius*np.cos(angle)

# Points
center = gmsh.model.geo.addPoint(radius, height, 0)
P1 = gmsh.model.geo.addPoint(radius-int(bou_length/2), 0, 0)
P2 = gmsh.model.geo.addPoint(radius+int(bou_length/2), 0, 0)
P3 = gmsh.model.geo.addPoint(radius+int(bou_length/2), bou_height, 0)
P4 = gmsh.model.geo.addPoint(radius-int(bou_length/2), bou_height, 0)
P13 = gmsh.model.geo.addPoint(radius, 0, 0)
P14 = gmsh.model.geo.addPoint(radius, 6, 0)

P5 = gmsh.model.geo.addPoint(radius-int(bou_length/2), 2*height-bou_height, 0)
P6 = gmsh.model.geo.addPoint(radius+int(bou_length/2), 2*height-bou_height, 0)
P7 = gmsh.model.geo.addPoint(radius+int(bou_length/2), 2*height, 0)
P8 = gmsh.model.geo.addPoint(radius-int(bou_length/2), 2*height, 0)
P15 = gmsh.model.geo.addPoint(radius, 2*height, 0)
P16 = gmsh.model.geo.addPoint(radius, 2*height-6, 0)

x, y = rotate_line_segment(radius, height, radius+crack_length/2-crack_width/2, height, crack_angle)
center1 = gmsh.model.geo.addPoint(x, y, 0)
x, y = rotate_line_segment(radius, height, radius+crack_length/2-crack_width/2, height-crack_width/2, crack_angle)
P9 = gmsh.model.geo.addPoint(x, y, 0)
x, y = rotate_line_segment(radius, height, radius+crack_length/2-crack_width/2, height+crack_width/2, crack_angle)
P10 = gmsh.model.geo.addPoint(x, y, 0)

x, y = rotate_line_segment(radius, height, radius-crack_length/2+crack_width/2, height, crack_angle)
center2 = gmsh.model.geo.addPoint(x, y, 0)
x, y = rotate_line_segment(radius, height, radius-crack_length/2+crack_width/2, height-crack_width/2, crack_angle)
P11 = gmsh.model.geo.addPoint(x, y, 0)
x, y = rotate_line_segment(radius, height, radius-crack_length/2+crack_width/2, height+crack_width/2, crack_angle)
P12 = gmsh.model.geo.addPoint(x, y, 0)


# Curve
line1 = gmsh.model.geo.addLine(P1, P13)
line2 = gmsh.model.geo.addLine(P13, P14)
line3 = gmsh.model.geo.addLine(P14, P4)
line4 = gmsh.model.geo.addLine(P4, P1)
gmsh.model.geo.addCurveLoop([line1, line2, line3, line4], 1)

line5 = gmsh.model.geo.addLine(P13, P2)
line6 = gmsh.model.geo.addLine(P2, P3)
line7 = gmsh.model.geo.addLine(P3, P14)
gmsh.model.geo.addCurveLoop([line5, line6, line7, -line2], 2)

line11 = gmsh.model.geo.addLine(P5, P16)
line12 = gmsh.model.geo.addLine(P16, P15)
line13 = gmsh.model.geo.addLine(P15, P8)
line14 = gmsh.model.geo.addLine(P8, P5)
gmsh.model.geo.addCurveLoop([line11, line12, line13, line14], 3)

line15 = gmsh.model.geo.addLine(P16, P6)
line16 = gmsh.model.geo.addLine(P6, P7)
line17 = gmsh.model.geo.addLine(P7, P15)
gmsh.model.geo.addCurveLoop([line15, line16, line17, -line12], 4)

#for i in np.array([line1, line3, line5, line7, line11, line13, line15, line17]):
#    gmsh.model.geo.mesh.setTransfiniteCurve(i, 16)
#for i in np.array([line2, line4, line6, line12, line14, line16]):
#    gmsh.model.geo.mesh.setTransfiniteCurve(i, int(6 / h) + 1)

for i in range(1, 5):
    gmsh.model.geo.addPlaneSurface([i], i)
    gmsh.model.geo.mesh.setTransfiniteSurface(i)
    gmsh.model.geo.mesh.setRecombine(2, i)


arc3 = gmsh.model.geo.addCircleArc(P9, center1, P10)
arc4 = gmsh.model.geo.addCircleArc(P11, center2, P12)
line9 = gmsh.model.geo.addLine(P9, P11)
line10 = gmsh.model.geo.addLine(P10, P12)
gmsh.model.geo.addCurveLoop([arc3, line10, -arc4, -line9], 5)

arc1 = gmsh.model.geo.addCircleArc(P2, center, P7)
arc2 = gmsh.model.geo.addCircleArc(P1, center, P8)
#gmsh.model.geo.addCurveLoop([line1, arc1, line7, -arc2], 4)
gmsh.model.geo.addCurveLoop([arc1, -line16, -line15, -line11, -line14, -arc2, -line4, -line3, -line7, -line6], 6)

gmsh.model.geo.addPlaneSurface([6, 5], 5)
#gmsh.model.geo.addPlaneSurface([4], 4)
gmsh.model.geo.mesh.setRecombine(2, 5)


gmsh.model.geo.synchronize()  # 同步到模型

# 生成二维网格
gmsh.option.setNumber("Mesh.Algorithm", 5)
#gmsh.option.setNumber("Mesh.RecombinationAlgorithm",3)
gmsh.model.mesh.setSize(gmsh.model.getEntities(0), h)
gmsh.model.mesh.generate(2)
gmsh.write("data\\mesh\\mesh.msh")  # 生成.msh网格文件


gmsh.fltk.run()  # 图形界面显示
gmsh.finalize()  # 关闭gmsh

# ----------------------------------------------------------------------------------------------------------------------
mesh = meshio.read("data\\mesh\\mesh.msh") # 读取gmsh网格数据
elements = mesh.cells_dict["quad"] # quad：获取四边形单元
nodes = mesh.points # 获取网格节点
m = len(elements) # 单元总数
n = len(nodes)    # 节点总数
elements = elements.astype(int)
dist = []
for i in range(0, m):
    vertices = nodes[elements[i, :], :]
    P1 = vertices[0, :]
    P2 = vertices[1, :]
    P3 = vertices[2, :]
    P4 = vertices[3, :]
    dist1 = np.sqrt((P1[0]-P2[0])**2 + (P1[1]-P2[1])**2)
    dist2 = np.sqrt((P2[0]-P3[0])**2 + (P2[1]-P3[1])**2)
    dist3 = np.sqrt((P3[0]-P4[0])**2 + (P3[1]-P4[1])**2)
    dist4 = np.sqrt((P4[0]-P1[0])**2 + (P4[1]-P1[1])**2)
    dist.extend([np.max([dist1,dist2,dist3,dist4])])
    #dist.extend([dist1, dist2, dist3, dist4])

print('最大网格尺寸：',np.max(dist))
print('最小网格尺寸：',np.min(dist))
print('平均网格尺寸：',np.mean(dist))
print('中位数：', np.median(np.sort(dist)))
# ----------------------------------------------------------------------------------------------------------------------

'''
mesh = meshio.read("data\\mesh\\mesh.msh")
#print("mesh:", mesh)
nodes = mesh.points
elements = mesh.cells_dict["quad"]
print("number of nodes:", len(nodes))
print("number of elements:",len(elements))
'''
