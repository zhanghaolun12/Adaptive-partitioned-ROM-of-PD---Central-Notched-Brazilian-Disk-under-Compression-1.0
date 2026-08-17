import numpy as np
import time
'''
a = list()
b = list()

for i in range(5):
    a.append((i,i+1,i+2))

print(np.array(a))
b.extend(a)
print(b)
c = (1,2,3)

print(c)
'''
'''
import matplotlib.pyplot as plt
import numpy as np

# 设置字体为支持中文的宋体或者仿宋等
plt.rcParams['font.family'] = 'sans-serif'  # 设置字体家族为无衬线字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']  # 设置英文字体为 Times New Roman
plt.rcParams['text.usetex'] = True  # 启用 LaTeX 渲染
N = np.array([1600, 3600, 6400, 10000, 14400])
time = np.loadtxt("elapsed_time_different_mesh.txt")
time1 = np.array(time[:, 0])
time2 = np.array(time[:, 1])
time3 = np.array(time[:, 2])
time4 = np.array(time[:, 3])
time5 = np.array(time[:, 4])

plt.figure(1)
line1, = plt.loglog(N, time1, label='1', linewidth=2, linestyle='-', marker='o')
line2, = plt.loglog(N, time2, label='1', linewidth=2, linestyle='-', marker='d')
line3, = plt.loglog(N, time3, label='1', linewidth=2, linestyle='-', marker='>')
line4, = plt.loglog(N, time4, label='1', linewidth=2, linestyle='-', marker='s')
line5, = plt.loglog(N, time5, label='1', linewidth=2, linestyle='-', marker='^')

line6, = plt.loglog(N, 2e-6*(N**2), label=r'$O(N^2)$', linestyle='--', color='red', linewidth=1)
line7, = plt.loglog(N, 1.5e-4*N, label=r"$O(N)$", linestyle='-.', color='blue', linewidth=1)

plt.xlabel('Elements Count ($N$)')
plt.ylabel('Time (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

legend = plt.legend(loc='upper left', bbox_to_anchor=(0, 1), ncol=2)
plt.grid(True, which="both", linewidth=0.5)

plt.show()
'''
'''
perifem1 = np.loadtxt("data\\mesh\\peri_elements.txt")
perifem2 = np.loadtxt("data\\mesh\\peri_elements_kd.txt")
N = 1000
idx1 = list()
idx2 = list()
for i in range(len(perifem1)):
    if perifem1[i, -1] == N:
        idx1.append(perifem1[i, -2])
    if perifem2[i, -1] == N:
        idx2.append(perifem2[i, -2])

print(len(idx1),idx1)
print(len(idx2),idx2)
'''
import matplotlib.pyplot as plt
'''
N = np.array([35851, 83634, 151359, 239023, 346631]) # 近场单元个数
time = np.array([4.651, 6.832, 10.076, 13.824, 18.690])
time_ele = np.array([4.055, 5.5, 7.699, 10.121, 13.350])
time_assemble = np.array([0.596, 1.332, 2.377, 3.703, 5.340])
plt.figure(1)
plt.loglog(N, time_ele, label="Serial", linewidth=2, linestyle='-', marker='o')
plt.loglog(N, 1.5e-4*N, label="$O(N_{PE})$", linewidth=2, linestyle='-.')

plt.xlabel('The number of PeriFEMs')
plt.ylabel('The time for computing stiffness (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

plt.legend(loc='upper left')

plt.grid(True, which="both", linewidth=0.5)

plt.show()
'''
'''
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
N = np.array([35851, 83634, 151359, 239023, 346631]) # 近场单元个数
time1=np.array([4.651, 6.832, 10.076, 13.824, 18.690])
time2=np.array([4.207, 5.772, 7.823, 10.400, 13.746])

plt.figure(1)
plt.loglog(N, time1, label="Serial", linewidth=2, linestyle='-', marker='o')
plt.loglog(N, time2, label="Parallel", linewidth=2, linestyle='--', marker='s')
#plt.loglog(N, 1.5e-2*np.sqrt(N), label="$O(N_{PE})$", linewidth=2, linestyle='-.')

plt.xlabel('The number of PeriFEMs')
plt.ylabel('The time for computing stiffness (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

plt.legend(loc='upper left')

plt.grid(True, which="both", linewidth=0.5)

plt.show()
'''
'''
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'

data = np.loadtxt("data\\plot\\force_displacement.txt")
displacement = data[:, 0]
force = data[:, 1]

plt.figure()
plt.plot(displacement, force)

plt.xlabel("Displacement (mm)")
plt.ylabel("Force (N)")

plt.grid(True, which="both", linewidth=0.5)
# 设置边框粗细
ax = plt.gca()
ax.spines['top'].set_linewidth(1.5)
ax.spines['right'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
plt.show()

'''
'''
import meshio
import numpy as np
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


def read_msh(control_point):
    nodes = np.loadtxt("data\\mesh\\node_infor.txt")
    elements = np.loadtxt("data\\mesh\\ele_infor.txt")

    nodes = nodes[:, 1:]
    elements = elements[:, 1:]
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

        
        #检查每个单元的每个节点索引是否在删除节点列表中。
        #如果在该索引之后删除了节点，则将该单元的节点索引值减去相应的偏移量。
        #这种偏移量是由之前删除的节点数量决定的，因此对于当前索引大于删除节点索引的单元，需要进行相应的调整
        
        for i in range(1, int(len(de))):  # 遍历被移除的节点
            for j in range(0, m):  # 遍历所有单元
                for k in range(0, 4):  # 遍历单元的每个节点索引
                    if de[i - 1] < elements[j, k] < de[i]:
                        elements[j, k] -= i

        
        #检查每个单元的每个节点索引是否大于最后一个被删除节点的索引。
        #如果是，则将该节点索引减去已删除节点的数量，以便保持索引的正确性
        
        for j in range(0, m):
            for k in range(0, 4):
                if elements[j, k] > de[-1]:  # de[-1]表示列表最后一个元素
                    elements[j, k] -= len(de)

    np.savetxt("data\\mesh\\node_infor.txt", nodes)  # 保存节点信息
    np.savetxt("data\\mesh\\element_infor.txt", elements)  # 保存单元信息

    save_mesh(nodes, elements)

    return 0

control_point = [(0, 50)]
read_msh(control_point)
'''
