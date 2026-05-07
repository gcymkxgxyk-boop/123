import qutip as qt
import numpy as np
N = 3  # 每个比特 3 能级（0,1,2）

# 定义两个比特的湮灭算符
# 第一个比特：q1，第二个比特：q2
a1 = qt.tensor(qt.destroy(N), qt.qeye(N))  # 比特1 算符
a2 = qt.tensor(qt.qeye(N), qt.destroy(N))  # 比特2 算符
# 比特1
w1 = 5.0 * 2 * np.pi  # 频率 GHz
eta1 = -0.25 * 2 * np.pi  # 非谐性

# 比特2
w2 = 5.1 * 2 * np.pi
eta2 = -0.24 * 2 * np.pi
# 单个比特 1
H1 = w1 * a1.dag() * a1 + 0.5 * eta1 * a1.dag()*a1.dag()*a1*a1

# 单个比特 2
H2 = w2 * a2.dag() * a2 + 0.5 * eta2 * a2.dag()*a2.dag()*a2*a2

# 总哈密顿量 = 比特1 + 比特2
H = H1 + H2

# 初态：比特1=1，比特2=0 → |10>
psi0 = qt.tensor(qt.basis(N,1), qt.basis(N,0))

# 时间
t = np.linspace(0, 50, 100)

# 跑演化
result = qt.sesolve(H, psi0, t)

# 看 |10> 概率
pop = [np.abs(psi0.overlap(s))**2 for s in result.states]
print("最后概率：", pop[-1])
