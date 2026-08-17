import numpy as np
import matplotlib.pyplot as plt

'''a=np.array([[5,2,3,4], [4,3,2,1], [5,6,7,8],[7,8,9,0]])

print(a)

idx = np.array([0,2]).astype(int)
a[idx,:]=0
a[idx, idx] = 1
print(a)'''


b = np.loadtxt(r"F:\Program\PD-code\example\Central Notched Brazilian Disk under Compression7\result\force30.txt")
f = np.loadtxt(r"F:\Program\PD-code\example\Central Notched Brazilian Disk under Compression7\result\force30.txt")
n = len(b)
# 构造系数矩阵 A = b^T ⊗ I
A = np.kron(b.reshape(1, -1), np.eye(n))
# 广义逆求解
k = np.linalg.pinv(A) @ f
K = k.reshape(n, n)