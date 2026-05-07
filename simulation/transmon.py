import numpy as np
import scqubits as scq
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
#中文
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

#参数
EJmax=30# GHz
EC=0.3# GHz
ng=0
ncut=30
flux=0
d=0

#调库
transmon=scq.TunableTransmon(
    EJmax=EJmax,
    EC=EC,
    ng=ng,
    ncut=ncut,
    d=d,
    flux=flux
)

flux_vals=np.linspace(-1.0, 1.0, 201)
omega01=[]
omega12=[]

for f in flux_vals:
    transmon.flux=f
    evals=transmon.eigenvals()
    e0, e1, e2=evals[:3]
    omega01.append(e1-e0)
    omega12.append(e2-e1)

omega01=np.array(omega01)
omega12=np.array(omega12)

#坐标
plt.figure(figsize=(9, 5))
plt.plot(flux_vals, omega01, 'b-', linewidth=2.5, label=r'$\omega_{01}$ 0→1能级')
plt.plot(flux_vals, omega12, 'r--', linewidth=2.5, label=r'$\omega_{12}$ 1→2能级')

#坐标轴
plt.xlabel(r'外加磁通 $\Phi/\Phi_0$', fontsize=14)
plt.ylabel('跃迁频率 (GHz)', fontsize=14)
plt.title('Transmon 能级跃迁频率随外加磁通变化', fontsize=14)

plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()

plt.savefig("transmon.png", dpi=300)
plt.show()

