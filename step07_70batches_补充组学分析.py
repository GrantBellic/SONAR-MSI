import os
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import cv2



sample_table = pd.read_excel(r'70批样信息表.xlsx')
peak_table = pd.read_table("70batches.txt",skiprows=4) # MS-DIAL导出的对齐后峰
peak_table = peak_table.sort_values(by='Average Rt(min)').reset_index(drop=True) # 按保留时间排序
peak_table = peak_table[(peak_table['Average Rt(min)']<=20)&(peak_table['Average Rt(min)']>1.6)]

img_path = 'imgdata/MS224/ALL'
ticpath = r'G:\WatersData\LZ0415.PRO\TIC'
fnames = sample_table['File Name'][2:] # 去除空白批次
class1 = sample_table['class1'][2:]
class2 = sample_table['class2'][2:]

img1s = []
img2s = []
peaks = []
imgs = []
tics = []
for n in fnames:
    img = cv2.imread(os.path.join(img_path,n+".mzXML.png"))
    imgs.append(img)
    peaks.append(peak_table[n])
    tic = pd.read_table(os.path.join(ticpath,n+".txt"),names=['RT','Value'])
    tic.index = tic['RT']
    tic = tic.drop(columns=['RT'])
    tics.append(tic)


    
# 合并特征峰数据
peaks = pd.concat(peaks,axis=1)
peaks = peaks.T
peaks['class'] = list(class2) # index 不一样 不能直接用Series补充内容

GL = peaks[peaks['class']=='GL'].iloc[:,:-1] # 删除class
GS = peaks[peaks['class']=='GS'].iloc[:,:-1]


pv = []
fc = []
for i in range(len(GL)):
    s,p = stats.ttest_ind(GL.iloc[:,i], GS.iloc[:,i])
    _fc = (GL.iloc[:,i].mean() - GS.iloc[:,i].mean())/GL.iloc[:,i].mean()
    pv.append(p)
    fc.append(_fc)
    
    
    
from mpl_toolkits.mplot3d import Axes3D
# 创建数据
# Z = peaks.iloc[:,:-1].values
# Z = Z.T/Z.max(axis=1)
tics = pd.concat(tics,axis=1)
tics.index = np.round(tics.index,0)
tics = tics/tics.max(axis=0)
Z = tics
x = np.linspace(0, Z.shape[0], Z.shape[0])
y = np.linspace(0, Z.shape[1], Z.shape[1])
X, Y = np.meshgrid(x, y)

fig = plt.figure(figsize=(8,6),dpi=150)
ax = fig.add_subplot(111, projection='3d')

# 绘制3D图形,TIC图
ax.plot_surface(X, Y, Z.T, cmap='plasma')
ax.set_ylabel('Spcies')
ax.set_yticks(np.linspace(0,Z.shape[1]-1,8,dtype=int),class2.values[np.linspace(0,Z.shape[1]-1,8,dtype=int)])
ax.set_xlabel('Retention time')
ax.set_xticks(np.linspace(0,Z.shape[0]-1,6,dtype=int),[0,5,10,15,20,25])
ax.set_zlabel('Relative intensity (%)')
plt.tight_layout()
plt.savefig('D:\科研\毕业相关\寿仙谷\中药数字化样本制备技术\Figures\TIC_3d_plot',dpi=300)


# figure 示例MSI解析结果

# 导入标准品表
standards = pd.read_excel("25min标准品.xlsx").dropna(subset=["RT"])
RT = standards['RT']
MZ = standards['MZ']
# RT 转化为x坐标,一共20min,224像素点,则
x = [int((r-1.605)/(19.927-1.605)*224) for r in RT]
# MZ 转换y坐标,一共800mz,224像素点,则
y = [int((m-201.055)/(772.56-201.055)*224) for m in MZ]
# 导入示例赤芝SONAR-MSI
demo_img = cv2.imread(os.path.join(img_path,"LZM230415-14.mzXML.png"))

plt.scatter(x,y,c='r',marker="o",)
plt.xlim(0,224)
plt.ylim(0,224)
plt.imshow(img)
plt.show()