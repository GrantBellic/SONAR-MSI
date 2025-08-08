import os
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import cv2
from img_similarity import *
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate,KFold
from sklearn.metrics import (confusion_matrix,accuracy_score,
                             silhouette_score,davies_bouldin_score,
                             calinski_harabasz_score)



sample_table = pd.read_excel(r'70批样信息表.xlsx')
peak_table = pd.read_table("70batches.txt",skiprows=4) # MS-DIAL导出的对齐后峰
peak_table = peak_table.sort_values(by='Average Rt(min)').reset_index(drop=True) # 按保留时间排序
peak_table = peak_table[(peak_table['Average Rt(min)']<=20)&(peak_table['Average Rt(min)']>1.6)]

fnames = sample_table['File Name'][2:] # 去除空白批次
class1 = sample_table['class1'][2:]
class2 = sample_table['class2'][2:]
filepath1 = r'G:\WatersData\LZ0415.PRO\xmlfiles\MS_2241'
filepath2 = r'G:\WatersData\LZ0415.PRO\xmlfiles\MS_2242'
ticpath = r'G:\WatersData\LZ0415.PRO\TIC'

img1s = []
img2s = []
tics = []
imgs = []
img_labels = []
for n in fnames:
    img1 = cv2.imread(os.path.join(filepath1,n+".mzXML.png"))
    img2 = cv2.imread(os.path.join(filepath2,n+".mzXML.png"))
    img_labels += list(sample_table[sample_table['File Name']==n]['class2'])
    tic = pd.read_table(os.path.join(ticpath,n+".txt"),names=['RT','Value'])
    tic.index = tic['RT']
    tic = tic.drop(columns=['RT'])
    img = img1.copy()
    img[:,:,1] = img2[:,:,1]
    img1s.append(img1)
    img2s.append(img2)
    imgs.append(img)
    tics.append(tic)
    # plt.imsave(f'G:\\WatersData\\LZ0415.PRO\\xmlfiles\\MS22412\\{n}.png', img)

peaks = [peak_table[i] for i in fnames]
peaks = np.array(peaks)

# 按类别划分谱峰,制作特征指纹
cpeaks = []
for c in class2.unique():
    sample_ids = sample_table[sample_table['class2']==c]['File Name']
    peaks = peak_table[sample_ids]
    peaks.columns = [c]*peaks.shape[1]
    cpeaks.append(peaks)
cpeaks = pd.concat(cpeaks,axis=1)
# 保存谱峰结果到本地
np.save('改label结果/peak.npy',cpeaks.values)
cpeaks.T.to_csv('改label结果/peaks.csv')

cpeaks = np.sqrt(cpeaks)
cpeaks.index = peak_table['Average Rt(min)'].round(2)
# plt.figure(dpi=200)
# sns.heatmap(cpeaks.T,cmap='jet')
# plt.savefig('../Figures/peak_fingerprint',dpi=300)

# gamma变化增强图片对比度，用于画示例图    
# gamma = 8
# imgg = img/255.0
# imgg = np.power(imgg,gamma)
# plt.subplot(121)
# plt.imshow(imgg)
# plt.subplot(122)
# plt.imshow(img)



# 保存图像
_img1s = [i[:,:,0].reshape(-1) for i in imgs]
_img1s = np.array(_img1s)
np.save('改label结果/MS1.npy', _img1s)
pd.DataFrame(_img1s,index=img_labels).to_csv('改label结果/MSI.csv')
# In[]    
sns.set_theme(rc={"figure.dpi": 150,
                  "font.family":"Arial",
                  "xtick.labelsize":18,
                  "ytick.labelsize":18,
                  'legend.fontsize': 18,
                  })

from plot_pca import *
plt.rcParams['font.family'] = 'Arial'
scores = []
pca = PCA()
# _tics = [t.values[:3000] for t in tics] # 强制对齐
# _tics = np.hstack(_tics)
x = pca.fit_transform(peaks)
# x = pca.fit_transform(_tics.T)
y = class2.values

cmap = plt.get_cmap('Accent')
temp = set(class2)
temp_map = {b:cmap(a) for a,b in enumerate(temp)}
colors = class2.map(temp_map)
colors.name = 'colors'

df = pd.concat([sample_table,pd.DataFrame(x),colors],axis=1)


# 三个指标评价PCA聚类程度
# 1. 轮廓系数，得分越高越好，接近1说明聚类合理
SC = silhouette_score(x,class2).round(2)
# 2. CH分数，CH值越大越好
CHI = calinski_harabasz_score(x, class2).round(2)
# 3. DBI分数，得分越小越好
DBI = davies_bouldin_score(x, class2).round(2)
scores.append([SC,CHI,DBI])
plt.figure(dpi=150)
for c in temp:
    sub = df[df['class2']==c]
    plt.scatter(sub[0],sub[1],c=sub['colors'],label=c)
    plt.xlabel("PC1({:.2f}%)".format(pca.explained_variance_ratio_[0]*100))
    plt.ylabel("PC2({:.2f}%)".format(pca.explained_variance_ratio_[1]*100))
plt.legend()
plt.title(f'PEAKS SC:{SC}, CHI: {CHI}, DBI: {DBI}',fontsize=18)
plt.savefig("step05结果/Peak",dpi=300)
plt.close()



# MSI
pca = PCA(n_components=2)
_img1s = [i[:,:,0].reshape(-1) for i in imgs]
_img1s = np.array(_img1s)
x = pca.fit_transform(_img1s)

cmap = plt.get_cmap('Accent')
temp = set(class2)
temp_map = {b:cmap(a) for a,b in enumerate(temp)}
colors = class2.map(temp_map)
colors.name = 'colors'

df = pd.concat([sample_table,pd.DataFrame(x),colors],axis=1)
# 1. 轮廓系数，得分越高越好，接近1说明聚类合理
SC = silhouette_score(x,class2).round(2)
# 2. CH分数，CH值越大越好
CHI = calinski_harabasz_score(x, class2).round(2)
# 3. DBI分数，得分越小越好
DBI = davies_bouldin_score(x, class2).round(2)
scores.append([SC,CHI,DBI])

plt.figure(dpi=150)
for c in temp:
    sub = df[df['class2']==c]
    plt.scatter(sub[0],sub[1],c=sub['colors'],label=c)
    plt.xlabel("PC1({:.2f}%)".format(pca.explained_variance_ratio_[0]*100))
    plt.ylabel("PC2({:.2f}%)".format(pca.explained_variance_ratio_[1]*100))
plt.legend()
plt.title(f'MS1 SC:{SC}, CHI: {CHI}, DBI: {DBI}',fontsize=18)

plt.savefig("step05结果/MS1",dpi=300)

# ---------------------------------------------------------------------------------#
# MS1+MS2
pca = PCA(n_components=2)
_img1s = [np.vstack((i[:,:,0],i[:,:,1])).reshape(-1) for i in imgs]
_img1s = np.array(_img1s)
x = pca.fit_transform(_img1s)

cmap = plt.get_cmap('Accent')
temp = set(class2)
temp_map = {b:cmap(a) for a,b in enumerate(temp)}
colors = class2.map(temp_map)
colors.name = 'colors'

df = pd.concat([sample_table,pd.DataFrame(x),colors],axis=1)
# 1. 轮廓系数，得分越高越好，接近1说明聚类合理
SC = silhouette_score(x,class2).round(2)
# 2. CH分数，CH值越大越好
CHI = calinski_harabasz_score(x, class2).round(2)
# 3. DBI分数，得分越小越好
DBI = davies_bouldin_score(x, class2).round(2)
scores.append([SC,CHI,DBI])

plt.figure(dpi=150)
for c in temp:
    sub = df[df['class2']==c]
    plt.scatter(sub[0],sub[1],c=sub['colors'],label=c)
    plt.xlabel("PC1({:.2f}%)".format(pca.explained_variance_ratio_[0]*100))
    plt.ylabel("PC2({:.2f}%)".format(pca.explained_variance_ratio_[1]*100))
plt.legend()
plt.title(f'MS1+MS2 SC:{SC}, CHI: {CHI}, DBI: {DBI}',fontsize=18)
plt.savefig("step05结果/MS1+2",dpi=300)