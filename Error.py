import numpy as np
import time
import matplotlib.pyplot as plt
import math

RE_mean = list()
RRMSE_mean = list()
RRMSE_lower = list()
RRMSE_upper = list()
L2_mean = list()
L2_lower = list()
L2_upper = list()
N = 25
for i in range(1, N+1):
    j = str(i)
    RE = np.loadtxt('data\\Error\\relative_error'+j+'.txt')
    RE_mean.append(np.mean(RE))
    RRMSE = np.loadtxt('data\\Error\\RRMSE_error'+j+'.txt')
    RRMSE_mean.append(np.mean(RRMSE[:, 1]))
    RRMSE_lower.append(np.min(RRMSE[:, 1]))
    RRMSE_upper.append(np.max(RRMSE[:, 1]))

    L2 = np.loadtxt('data\\Error\\L2_error' + j + '.txt')
    L2_mean.append(np.mean(L2[:, 1]))
    L2_lower.append(np.min(L2[:, 1]))
    L2_upper.append(np.max(L2[:, 1]))

print(RRMSE_mean)
print(RRMSE_lower)
print(RRMSE_upper)

RRMSE_mean = np.array(RRMSE_mean)
RRMSE_lower = np.array(RRMSE_lower)
RRMSE_upper = np.array(RRMSE_upper)

error_bars = np.array([RRMSE_mean - RRMSE_lower, RRMSE_upper - RRMSE_mean])

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.figure()
#plt.semilogy(np.linspace(1, 8, 8), RRMSE_mean)
plt.errorbar(np.linspace(1, N, N), RRMSE_mean, yerr=error_bars, fmt='-o', capsize=4, capthick=2, elinewidth=2, linewidth=2)
plt.yscale('log')
plt.xlabel('Number of bases', fontsize=12)
plt.ylabel('Errors', fontsize=12)
plt.xticks(np.linspace(0, 25, 6))
plt.title('RRMSE vs. POD basis',fontsize=12)
plt.grid()

print(L2_mean)
print(L2_lower)
print(L2_upper)
L2_mean = np.array(L2_mean)
L2_lower = np.array(L2_lower)
L2_upper = np.array(L2_upper)
L2error_bars = np.array([L2_mean - L2_lower, L2_upper - L2_mean])
lower = math.floor(math.log10(abs(np.min(L2_lower))))
upper = math.floor(math.log10(abs(np.max(L2_upper))))
plt.figure()
#plt.semilogy(np.linspace(1, 8, 8), RRMSE_mean)
plt.errorbar(np.linspace(1, N, N), L2_mean, yerr=L2error_bars, fmt='-o', capsize=4, capthick=2, elinewidth=2, linewidth=2, color=(1.0000, 0.4980, 0.0549))
plt.yscale('log')
plt.xlabel('Number of bases', fontsize=12)
plt.ylabel('Errors', fontsize=12)
plt.xticks(np.linspace(0, 25, 6))
plt.title('L2 Error vs. POD basis',fontsize=12)
plt.grid()
plt.show()