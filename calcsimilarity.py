import os
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import cv2
from img_similarity import *

def calRSD(t_repeatmat,thresholds,mslevel=1):
    t_rsd = t_repeatmat.std(axis=1)/t_repeatmat.mean(axis=1)
    
    # 下面是MSI数据rsd
    if mslevel == 1:
        path = r'F:\WatersData\test1.PRO\Data\20230110\SONAR\MS1'
    elif mslevel == 2:
        path = r'F:\WatersData\test1.PRO\Data\20230110\SONAR\MS2'
    fnames = os.listdir(path)
    mats = [pd.read_csv(os.path.join(path,f)).iloc[:,1:] for f in fnames if '.csv' in f]

    mats = [m.values.reshape(-1,1) for m in mats]
    X = np.hstack(mats)
    repeatmat = X[:,:5]
    max_x = repeatmat.max(axis=1)
    res = []
    rsds = []
    feats = []
    
    for t in thresholds:
        testX = repeatmat[max_x>t]
        rsd = testX.std(axis=1)/(testX.mean(axis=1)+1e-8)
        nrsd = rsd[~np.isnan(rsd)]
        res.append(nrsd)
        rsds.append(np.mean(nrsd))
        feats.append(len(nrsd))
    # 合并传统方法结果
    if mslevel == 1:
        res.append(t_rsd)
        rsds.append(np.mean(t_rsd))
        feats.append(len(t_rsd))
        thresholds.append('canonical')
    return X,res,rsds,feats,thresholds

path1 = r'F:\WatersData\test1.PRO\Data\20230110\SONAR\MS1'
path2 = r'F:\WatersData\test1.PRO\Data\20230110\SONAR\MS2'
ms1_imgs = os.listdir(path1)
ms2_imgs = os.listdir(path2)
img1s = []
img2s = []
imgs = []
for n in ms1_imgs:
    if 'png' in n:
        img1 = cv2.imread(os.path.join(path1,n))
        img2 = cv2.imread(os.path.join(path2,n))
        img = img1.copy()
        img[:,:,1] = img2[:,:,1]
        img1s.append(img1)
        img2s.append(img2)
        imgs.append(img)

        
h1 = np.array([cmpHash(aHash(a),aHash(b)) for a in imgs for b in imgs])
h1.resize(6,6)
h2 = np.array([cmpHash(aHash(a),aHash(b)) for a in imgs for b in img1s])
h2.resize(6,6)
h3 = np.array([cmpHash(aHash(a),aHash(b)) for a in imgs for b in img2s])
h3.resize(6,6)
dist1 = np.array([a[:,:,0].reshape(-1,) for a in imgs]).T

plt.subplot(1,3,1)
sns.heatmap(h1,annot=True,cmap='Blues')
plt.title("MS1+MS2")
plt.subplot(1,3,2)
sns.heatmap(h2,annot=True,cmap='Blues')
plt.title("MS1")
plt.subplot(1,3,3)
sns.heatmap(h3,annot=True,cmap='Blues')
plt.title("MS2")

# n4 = classify_hist_with_split(img1, img2)
# print('三直方图算法相似度：', n4)
 
# n5 = calculate(img1, img2)
# print("单通道的直方图", n5)
# In[] RSD distribution
thresholds = [10,50,100,200,500,1000]
fill = 0.5
snt = 10
mslevel = 2
data = pd.read_table(r'预处理数据\SONAR_mse.txt',skiprows=4)
col_list = [f'LZM230110-{i}A' for i in range(38,44)]
data = data[(data['Fill %']>=fill)&(data['S/N average']>=snt)].reset_index(drop=True)
data = data.dropna(subset=['MS/MS spectrum'])
data['ms2cov'] = data['MS/MS spectrum'].apply(lambda x:len(x.split(' ')))
num_feat = len(data)
ms2_cov = data['ms2cov'].sum()
t_mat = data[col_list].values
X,res,rsds,feats,thresholds = calRSD(t_mat,thresholds,mslevel=mslevel)
sns.set_style("whitegrid")
plt.figure(figsize=(10,8),dpi=150)
sns.violinplot(data=res,palette="light:g", inner="points", orient="h")
plt.yticks(ticks=range(len(thresholds)),labels=[str(t) for t in thresholds])
plt.ylabel("Threshold")
plt.xlabel("RSD distribution")

# 导出threshold,rsd 数据
output = pd.DataFrame({'RSD':rsds,
                       'features':feats},index=thresholds)
output.to_csv(f'imgvscano_thresh{mslevel}.csv')

# In[] similarity
X_t = X[X.mean(axis=1)>0].T
corr1 = np.corrcoef(X_t)
sns.heatmap(corr1,annot=True,cmap='Blues')
