import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
import math
import sys

'''
my_list = [[1,2,3,4],[5,6,7,8],[4,3,2,1]]
my_array = np.array(my_list)
print("my_list:",my_list)
print("my_array",my_array)

print(my_list[1][0])
#my_array=my_array.tolist()
print(my_array[1][0])
print(my_array[1,0])
'''

'''
temp = np.zeros((2,4))
mylist = list()

for i in range(0,4):
    mylist.append(temp)

print(mylist)
print(mylist[0])
print(mylist[0][0])
print(mylist[0][0,:].tolist())

print(np.array([[1] + [2]]))

print(np.zeros(1))
'''
'''
a = [1,2,3]
b = [4,5,6]
c = [7,8,9]
d = [1,3,5]
u = np.array([a+b,c+d])
#u = np.array(a+b)
print(u)
print(len(u))
print(u[0])

dif = list()
for i in range(0,4):
    dif.append(u)

print(dif[0])
'''
'''
e = [1,2,3,4,5,6,7,8,9,10]
e_p = np.array([2 * e[0], 2 * e[0] + 1, 2 * e[1], 2 * e[1] + 1, 2 * e[2], 2 * e[2] + 1, 2 * e[3], 2 * e[3] + 1,  # 第一个单元
                        2 * e[4], 2 * e[4] + 1, 2 * e[5], 2 * e[5] + 1, 2 * e[6], 2 * e[6] + 1, 2 * e[7], 2 * e[7] + 1]) # 第二个单元
print(e_p)
'''

'''
data = [1,2,3,4]
row = [0,1,2,3]
col = [1,1,2,0]
m = csr_matrix((data,(row,col)), shape = (4,4))
print('m=',m)
print(m.toarray())
a=[]
b=[]
for i in range(0,3):
    a.append(data)
    b.extend(data)
print("a=",a)
print("b=",b)
print(np.tile(data,4))
print(np.reshape(np.tile(data,4),(4,4)))
print(np.reshape(a,(12)))
'''

'''
data = [1,2,2,1,4]
row_ind = [0,1,2,0,2]
col_ind = [0,2,1,0,0]
m = csr_matrix((data,(row_ind,col_ind)), shape = (3,3))
print(m.toarray())
'''

'''
m = 3
gn = 4
bond_flag = np.zeros((m, m, gn, gn), dtype='int8')
print(bond_flag)
print(type(bond_flag))
'''

'''
# ------ 边界点信息 -------
bou_u1 = np.loadtxt("data\\mesh\\bou_u.txt")
bou_d1 = np.loadtxt("data\\mesh\\bou_d.txt")
bou_l1 = np.loadtxt("data\\mesh\\bou_l.txt")
bou_r1 = np.loadtxt("data\\mesh\\bou_r.txt")
nodes1 = np.loadtxt("data\\mesh\\nodes.txt")

bou_u1 = bou_u1.astype(int)
bou_d1 = bou_d1.astype(int)
bou_l1 = bou_l1.astype(int)
bou_r1 = bou_r1.astype(int)

bou_u2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_u.txt")
bou_d2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_d.txt")
bou_l2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_l.txt")
bou_r2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_r.txt")
nodes2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\nodes.txt")
bou_u2 = bou_u2.astype(int)
bou_d2 = bou_d2.astype(int)
bou_l2 = bou_l2.astype(int)
bou_r2 = bou_r2.astype(int)

print(bou_d1-bou_d2)
print(bou_d1-bou_d2)
print(bou_l1-bou_l2)
print(bou_r1-bou_r2)

print("横坐标最大误差：", np.max(nodes1[:, 0]-nodes2[:, 0]), "   最大误差对应节点序号：", np.argmax(nodes1[:, 0]-nodes2[:, 0]))
print("纵坐标最大误差：", np.max(nodes1[:, 1]-nodes2[:, 1]), "   最大误差对应节点序号：", np.argmax(nodes1[:, 1]-nodes2[:, 1]))
'''

'''
n=4320
m=3120
k=32133
print('--------------------------------------')
print("|    {:8s} {:8d}".format('网格节点数：',n),'|'.rjust(10))
print("|    {:8s} {:8d}".format('网格单元数：',m),'|'.rjust(10))
print("|    {:8s} {:8d}".format('近场单元数：',k),'|'.rjust(10))
print('--------------------------------------')
'''

'''
a = list()
a.append((1,2,3,4))
a.append((5,6,7,8))
print(a)
print(a[0])
print(a[0][1])
print(type(a[0]))
'''

'''
count = 1
for i in range(0,10):
    count[0] += 1

print(count)
'''

'''
a=10
b=np.array([1,2,4,5,10])
c=a / b
print(c)

dam=np.zeros(10)
print(dam)
elements=np.array([[0,1,2,3],[4,5,6,7]]).astype(int)
elem_dam=np.array([2,4])
nodes_tag=np.array([1,2,1,2,4,2,1,2,1]).astype(int)
dam[elements[0, :]] += elem_dam[0] / nodes_tag[elements[0, :]]
print(dam)
'''

'''
step = 1
print("-------------------------------------")
print("  第",step,'加载步', '|'.rjust(20))
#print("|  {:1s} {:4d} {:8s}".format('第',12,'加载步'))
#print("|  {:1s} {:4d} {:8s}".format('第',120,'加载步'))
print("  最大位移值：", 1)
print("  最小位移值：", 2)
print("  最大损伤值：", 3)
print("-------------------------------------")
'''

'''
bou_u1 = np.loadtxt("data\\mesh\\bou_u.txt")
bou_d1 = np.loadtxt("data\\mesh\\bou_d.txt")
bou_l1 = np.loadtxt("data\\mesh\\bou_l.txt")
bou_r1 = np.loadtxt("data\\mesh\\bou_r.txt")
nodes1 = np.loadtxt("data\\mesh\\nodes.txt")

bou_u2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_u.txt")
bou_d2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_d.txt")
bou_l2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_l.txt")
bou_r2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\bou_r.txt")
nodes2 = np.loadtxt("C:\\Users\\Lenovo\\Desktop\\PeriFEM-Py-Qua2D\\data\\mesh\\nodes.txt")

index = 450
print(nodes1[index])
print(nodes2[index])

print(np.linalg.norm(nodes1[0:450]-nodes2[0:450]))

print(nodes1[4])
print(nodes1[455])
'''

'''
dist = []
dist.extend([1,2])
dist.extend([3,4])
print(dist)

a = np.sqrt((5*np.pi*89)/(12*25.85**9*10.8**(-3)))
print(a)
'''
'''
f = open("elapsed_time_different_mesh_ununiform.txt", "a")
time = np.loadtxt('elapsed_time_perifem.txt')
elapsedtime = list()
for n in range(len(time[0])):
    elapsedtime.append(np.mean(time[:, n]))
    f.write(str(np.mean(time[:, n])))
    f.write(' ')

f.write('\n')
print(elapsedtime)
'''
'''
f = open("elapsed_time_para_different_mesh.txt", "a")
time = np.loadtxt('elapsed_time_para.txt')
elapsedtime = list()
for n in range(len(time[0])):
    elapsedtime.append(np.mean(time[:, n]))
    f.write(str(np.mean(time[:, n])))
    f.write(' ')

f.write('\n')
print(elapsedtime)
'''

# 设置全局字体属性
#plt.rcParams['font.family'] = 'sans-serif'  # 设置字体家族为无衬线字体
#plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
#plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
#plt.rcParams['font.serif'] = ['Times New Roman']  # 设置英文字体为 Times New Roman
# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.rcParams['text.usetex'] = True

N = np.array([1600, 3600, 6400, 10000, 14400])
N2 = np.array([1996, 4552, 8250, 12801, 18267])
time = np.loadtxt("elapsed_time_different_mesh.txt")
time1 = np.array(time[:, 0])
time2 = np.array(time[:, 1])
time3 = np.array(time[:, 2])
time4 = np.array(time[:, 3])
time5 = np.array(time[:, 4])

#time_para = np.loadtxt("elapsed_time_different_mesh_para.txt")
#time_para1 = np.array(time_para[:, 0])
#time_para2 = np.array(time_para[:, 1])
#time_para3 = np.array(time_para[:, 2])

plt.figure(1)
#line1, = plt.loglog(N, time1, label='Brute-force', linewidth=2, linestyle='-', marker='o')
#line2, = plt.loglog(N, time2, label='Vectorized BF', linewidth=2, linestyle='-', marker='d')
line3, = plt.loglog(N, time3, label='Quadtree', linewidth=2, linestyle='-', marker='>')
line4, = plt.loglog(N, time4, label='KDTree', linewidth=2, linestyle='-', marker='s')
line5, = plt.loglog(N, time5, label='Bucket', linewidth=2, linestyle='-', marker='^')

#line6, = plt.loglog(N2, 2e-6*(N2**2), label='$O(N^2)$', linestyle='--', color='red', linewidth=1)
#line7, = plt.loglog(N2, 3.8e-4*N2, label="$O(N)$", linestyle='-.', color='blue', linewidth=1)
#plt.loglog(N, 1e-5*N*np.log(N),label=r"$O(N\log(N))$", linestyle=':', color='blue', linewidth=1)
#plt.loglog(N, time_para1, label='Quadtree-para', linewidth=2, linestyle='-.', marker='>')
#plt.loglog(N, time_para2, label='KDTree-para', linewidth=2, linestyle='-.', marker='s')
#plt.loglog(N, time_para3, label='Bucket-para', linewidth=2, linestyle='-.', marker='^')

plt.xlabel('Number of elements $N$', fontname='Times New Roman')
plt.ylabel('CPU time (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

legend = plt.legend(loc='upper left', bbox_to_anchor=(0, 1), ncol=2)

plt.grid(True, which="both", linewidth=0.5)

plt.show()

'''
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.rcParams['text.usetex'] = True

N = np.array([1600, 3600, 6400, 10000, 14400])
N2 = np.array([1996, 4552, 8250, 12801, 18267])
time = np.loadtxt("elapsed_time_different_mesh_fixed_delta_ununiform.txt")
time1 = np.array(time[:, 0])
time2 = np.array(time[:, 1])
time3 = np.array(time[:, 2])
time4 = np.array(time[:, 3])

plt.figure(1)
line1, = plt.loglog(N2, time1, label='Brute-force', linewidth=2, linestyle='-', marker='o')
line2, = plt.loglog(N2, time2, label='Quadtree', linewidth=2, linestyle='-', marker='>')
line3, = plt.loglog(N2, time3, label='KDTree', linewidth=2, linestyle='-', marker='s')
line4, = plt.loglog(N2, time4, label='Bucket', linewidth=2, linestyle='-', marker='^')

line6, = plt.loglog(N2, 2e-6*(N2**2), label='$O(N^2)$', linestyle='--', color='red', linewidth=1)
#line7, = plt.loglog(N2, 3.8e-4*N2, label="$O(N)$", linestyle='-.', color='blue', linewidth=1)
#plt.loglog(N, 5e-5*N*np.log(N),label=r"$O(N\log(N))$", linestyle=':', color='blue', linewidth=1)

plt.xlabel('Number of elements $N$', fontname='Times New Roman')
plt.ylabel('CPU time (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

legend = plt.legend(loc='upper left', bbox_to_anchor=(0, 1), ncol=2)

plt.grid(True, which="both", linewidth=0.5)

plt.show()
'''

'''
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.rcParams['text.usetex'] = True

N = np.array([1600, 3600, 6400, 10000, 14400])
#N2 = np.array([1996, 4552, 8250, 12801, 18267])
time = np.loadtxt("elapsed_time_different_mesh.txt")
time_para = np.loadtxt("elapsed_time_different_mesh_para.txt")
time1 = np.array(time[:, 0])
time2 = np.array(time[:, 1])
time3 = np.array(time[:, 2])
time4 = np.array(time[:, 3])

plt.figure(1)
line1, = plt.loglog(N, time1, label='Brute-force', linewidth=2, linestyle='-', marker='o')
line2, = plt.loglog(N, time2, label='Quadtree', linewidth=2, linestyle='-', marker='>')
line3, = plt.loglog(N, time3, label='KDTree', linewidth=2, linestyle='-', marker='s')
line4, = plt.loglog(N, time4, label='Bucket', linewidth=2, linestyle='-', marker='^')

line6, = plt.loglog(N, 3e-7*(N**2), label='$O(N^2)$', linestyle='--', color='red', linewidth=1)
#plt.loglog(N, 1e-5*N*np.log(N),label=r"$O(N\log(N))$", linestyle=':', color='blue', linewidth=1)
plt.xlabel('Number of elements $N$', fontname='Times New Roman')
plt.ylabel('CPU time (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

legend = plt.legend(loc='upper left')

plt.grid(True, which="both", linewidth=0.5)

plt.show()
'''

'''
f = open("numba_stiffness_time_different_mesh.txt", "a")
time = np.loadtxt('numba_stiffness_time.txt')
elapsedtime = list()
for n in range(len(time[0])):
    elapsedtime.append(np.mean(time[:, n]))
    f.write(str(np.mean(time[:, n])))
    f.write(' ')

f.write('\n')
print(elapsedtime)
sys.exit()
'''

# 设置全局字体属性
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.rcParams['text.usetex'] = True

N = np.array([8008, 35851, 83634, 151359, 239023, 346631]) # 近场单元个数
time1 = np.loadtxt("stiffness_time_different_mesh.txt")
time2 = np.loadtxt("stiffness_time_different_mesh_para.txt")
numba_time1 = np.loadtxt("numba_stiffness_time_different_mesh.txt")
numba_time2 = np.loadtxt("numba_stiffness_time_different_mesh_para.txt")
time11 = np.array(time1[:, 1])
time21 = np.array(time2[:, 1])
numba_time11 = np.array(numba_time1[:, 1])
numba_time21 = np.array(numba_time2[:, 1])

plt.figure(1)
plt.loglog(N[1:], time11[1:], label="Serial", linewidth=2, linestyle='-', marker='o')
plt.loglog(N[1:], time21[1:], label="Parallel", linewidth=2, linestyle='--', marker='s')
plt.loglog(N[1:], numba_time11[1:], label='Numba-Serial', linewidth=2, linestyle='-', marker='d')
#plt.loglog(N[1:], numba_time21[1:], label='Numba-Parallel', linewidth=2, linestyle='-.', marker='>')
plt.loglog(N[1:], 1.5e-4*N[1:], label="$O(N_{PE})$", linewidth=2, linestyle='-.')

plt.xlabel('The number of PeriFEMs')
plt.ylabel('The time for computing stiffness (s)')
plt.xticks(fontname='Times New Roman')
plt.yticks(fontname='Times New Roman')

plt.legend(loc='upper left')

plt.grid(True, which="both", linewidth=0.5)

plt.show()
