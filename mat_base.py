'''
************************** 文件：mat_base.py **************************
'''
import numpy as np
from scipy import integrate
from numba import jit

'''
计算常微模量形式下一根键的微模量值
'''
def bond_mic_cons(s0, h, delta, l, a):

    if s0 > h * 1e-8 and s0 < delta:
        c0 = a
    else:
        c0 = 0

    return c0

'''
计算常微模量形式下的微模量系数
'''
def mat_base_cons(delta, E):

    a = 18 * E / (3.1415926 * delta ** 6)

    return a


'''
计算线性衰减微模量形式下一根键的微模量值
'''
def bond_mic_line(s0, h, delta, l, a):

    if s0 > h * 1e-8 and s0 < delta:
        c0 = a * (1 - s0 / delta)
    else:
        c0 = 0

    return c0

'''
计算线性衰减微模量形式下的微模量系数
'''
def mat_base_line(delta, E):

    a = 126 * E / (3.1415926 * delta ** 6)

    return a


'''
计算指数衰减微模量形式下一根键的微模量值(微模量函数c(|xi|))
'''
@jit(nopython=True)
def bond_mic_expo(s0, h, delta, l, a):
    # s0：节点之间的距离；h：网格尺寸；delta：近场范围尺寸；l：特征长度；a：微模量系数
    if s0 > h * 1e-8 and s0 < delta:
        c0 = a * np.exp(-s0 / l)
    else:
        c0 = 0
    return c0

'''
计算指数衰减微模量形式下的微模量系数c0
'''
def mat_base_expo(delta, l, E):
    #------------ 二维平面应力 --------------
    def f(x):
        return np.exp(-x / l) * x ** 5
    
    val, err = integrate.quad(f, 0, delta)
    
    a = 3 * E / (3.1415926 * val)

    return a
