import qutip as qt
import numpy as np
from qutip import destroy, qeye
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

#中文
plt.rcParams['font.sans-serif'] = ['SimHei']#用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False#正常显示负号

#参数
N=3#三能级系统
w1_val=4.16#GHz(Q1固定)
w2_idle_val=4.00#GHz(Q2初始)
wc_idle_val=5.45#GHz(耦合器ZZ-free点)
wc_cz_val=4.92#(CZ工作点)

w1=w1_val*2*np.pi
w2_iswap=w1_val*2*np.pi#iSWAP时Q2调谐至与Q1共振
w2_idle=w2_idle_val*2*np.pi
wc_idle=wc_idle_val*2*np.pi
wc_cz=wc_cz_val*2*np.pi
wc=wc_idle_val*2*np.pi

# 非谐性
eta1=-0.220*2*np.pi
eta2=-0.210*2*np.pi
etac=-0.090*2*np.pi

# 耦合强度
g1c=0.0725*2*np.pi
g2c=0.0715*2*np.pi
g12=0.0050*2*np.pi

#湮灭算符
b1=qt.tensor(qt.destroy(N), qt.qeye(N), qt.qeye(N))
bc=qt.tensor(qt.qeye(N), qt.destroy(N), qt.qeye(N))
b2=qt.tensor(qt.qeye(N), qt.qeye(N), qt.destroy(N))

def build_hamiltonian(a, b):
    #单体项
    H_qb1=w1*b1.dag()*b1+0.5*eta1*b1.dag()*b1.dag()*b1*b1
    H_qb2=a*b2.dag()*b2+0.5*eta2*b2.dag()*b2.dag()*b2*b2
    H_cpl=b*bc.dag()*bc+0.5*etac*bc.dag()*bc.dag()*bc*bc

    #耦合项
    H_int=(g1c*(b1-b1.dag())*(bc - bc.dag())+
           g2c*(b2-b2.dag())*(bc - bc.dag())+
           g12*(b1-b1.dag())*(b2 - b2.dag()))

    return H_qb1+H_qb2+H_cpl+H_int

#CZ门仿真
print("CZ门仿真")
H_cz=build_hamiltonian(w2_idle, wc_cz)
t_cz=np.linspace(0, 30, 300)

psi0_cz=qt.tensor(qt.basis(N, 1), qt.basis(N, 0), qt.basis(N, 1))#|101>
result_cz=qt.sesolve(H_cz, psi0_cz, t_cz)

# 计算与-|101>的保真度
fid_cz = qt.fidelity(result_cz.states[-1], -psi0_cz)
print(f"初态: |101⟩")
print(f"理想末态: -|101⟩")
print(f"CZ 门保真度: {fid_cz:.6f}")

# 画图CZ
pop_101=[np.abs(psi0_cz.overlap(s))**2 for s in result_cz.states]
plt.figure(figsize=(8, 4))
plt.plot(t_cz, pop_101, 'b-', lw=2.5, label=r'$|101\rangle$')
plt.xlabel("时间(ns)")
plt.ylabel("概率")
plt.title("CZ门动力学演化")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("CZ.png", dpi=300)
plt.show()



#iSWAP门
print("iSWAP门仿真")
#构建iSWAP哈密顿：Q1=Q2=4.16, Coupler=5.45
H_iswap=build_hamiltonian(w2_iswap, wc)
t_iswap=np.linspace(0, 26, 300)

#初态：|100>
psi0_iswap=qt.tensor(qt.basis(N, 1), qt.basis(N, 0), qt.basis(N, 0))

#末态：i|001>
psi_ideal_iswap=1j*qt.tensor(qt.basis(N, 0), qt.basis(N, 0), qt.basis(N, 1))# i|001>

# 演化
result_iswap=qt.sesolve(H_iswap, psi0_iswap, t_iswap)
# 计算与i|001>的保真度
fid_iswap=qt.fidelity(result_iswap.states[-1], psi_ideal_iswap)

print(f"初态: |100⟩ (Q1=1, C=0, Q2=0)")
print(f"理想末态: i|001⟩ (Q1=0, C=0, Q2=1)")
print(f"iSWAP保真度: {fid_iswap:.6f}")

# 画图iSWAP
pop_100=[np.abs(psi0_iswap.overlap(s))**2 for s in result_iswap.states]
pop_001=[np.abs(psi_ideal_iswap.overlap(s))**2 for s in result_iswap.states]
leak_state=qt.tensor(qt.basis(N, 0), qt.basis(N, 1), qt.basis(N, 0))
pop_leak=[np.abs(leak_state.overlap(s))**2 for s in result_iswap.states]

plt.figure(figsize=(8, 4))
plt.plot(t_iswap, pop_100, label=r'$|100\rangle$ (Q1)', lw=2.5)
plt.plot(t_iswap, pop_001, label=r'$|001\rangle$ (Q2)', lw=2.5)
plt.plot(t_iswap, pop_leak, '--', color='gray', label=r'$|010\rangle$', lw=2)
plt.xlabel("时间(ns)")
plt.ylabel("概率")
plt.title("ISWAP门仿真")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("ISWAP.png", dpi=300)
plt.show()