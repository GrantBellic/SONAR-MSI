import os
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import cv2
from img_similarity import *
from scipy.spatial.distance import cosine


def calRSD(t_repeatmat,thresholds,mslevel=1):
    t_rsd = t_repeatmat.std(axis=1)/t_repeatmat.mean(axis=1)
    
    # 下面是MSI数据rsd
    if mslevel == 1:
        path = r'G:\WatersData\LZ230214.PRO\xmlfiles\SONAR\MS_2241'
    elif mslevel == 2:
        path = r'G:\WatersData\LZ230214.PRO\xmlfiles\SONAR\MS_2242'
    fnames = os.listdir(path)
    # mats = [pd.read_csv(os.path.join(path,f)).iloc[:,1:] for f in fnames if '.png' in f]
    # mats = [m.values.reshape(-1,1) for m in mats]
    
    # 提取图片特征,作为灰度图读入
    mats = [cv2.imread(os.path.join(path,f))[:,:,0].reshape(-1,1) for f in fnames if ".png" in f]
    X = np.hstack(mats)
    repeatmat = X[:,:5]
    res = []
    rsds = []
    feats = []
    
    for t in thresholds:
        testX = [sum(repeatmat[:,i]>t) for i in range(repeatmat.shape[1]) ]# 计算每一个样本的特征数
        rsd = np.std(testX)/np.mean(testX)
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


def cosine_dst(u,v):
    return 1-np.dot(u,v)/(sum(u**2)+sum(v**2))

path1 = r'G:\WatersData\LZ230214.PRO\xmlfiles\SONAR\MS_2241'
path2 = r'G:\WatersData\LZ230214.PRO\xmlfiles\SONAR\MS_2242'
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

# 图像特征阈值
thresholds = [0,127,254]
dist1 = np.array([a[:,:,0].reshape(-1,) for a in img1s])
for t in thresholds:
    n_features = [sum(d>t) for d in dist1]
    print(n_features,np.mean(n_features),np.std(n_features)/np.mean(n_features))
cos1 = [1-cosine(dist1[i,:].astype(float), dist1.mean(axis=0)) for i in range(dist1.shape[0])]
print("Mean",np.mean(cos1).round(3),'RSD',np.std(cos1)/np.mean(cos1).round(3)*100)
np.save("图片余弦相似度.npy",cos1)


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
thresholds = [10,20,50,125]
fill = 0.0
snt = 0
mslevel = 1
data = pd.read_table(r'原始数据\SONAR_100.txt',skiprows=4)
col_list = [f'LZM230213-{i}A' for i in range(33,39)]
data = data[(data['Fill %']>=fill)&(data['S/N average']>=snt)].reset_index(drop=True)
data = data.dropna(subset=['MS/MS spectrum'])
data['ms2cov'] = data['MS/MS spectrum'].apply(lambda x:len(x.split(' ')))
innerSD = data[(abs(data['Average Rt(min)']-3.35)<0.1)&(abs(data['Average Mz']-321.007)<0.01)]
for k in col_list:
    data[k]/=innerSD[k].values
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
# X_t = X[X.mean(axis=1)>0].T
# corr1 = np.corrcoef(X_t)
# sns.heatmap(corr1,annot=True,cmap='Blues')
# In[] restirct of parameters,data were copied from msevssonar.R
# sns.set_theme(style="darkgrid")
# sns.set_theme(rc={"figure.dpi": 150,
#                   'figure.figsize': [12,6],
#                   'legend.fontsize': 5})
# plt.subplot(131)
# y = [1680,1610,1570,1440,1140]
# x = (0,10,20,30,50)
# sns.scatterplot(x=x,y=y)
# plt.subplot(132)
# y = [3680,1680,700,110,30]
# x = (1,5,10,20,30)
# sns.scatterplot(x=x,y=y)
# plt.subplot(133)
# y = [1740,1680,1550,1340,1060]
# x = (0,2,5,10,20)
# sns.scatterplot(x=x,y=y)

# In[] SONAR_100 数据结果处理

# 1. SN 阈值
res1 = []
df = pd.read_table("SONAR_100/Area_Base.txt",skiprows=4)
sn_thresh = [0,10,20]
for sn in sn_thresh:
    temp = df[df['S/N average']>sn].iloc[:,-8:]
    temp['1'] = temp.iloc[:,:6].mean(axis=1)  # 重新计算均值
    temp['1.1'] = temp.iloc[:,:6].std(axis=1)  # 重新计算标准差
    RSD = temp['1.1']/temp['1'] # 计算特征RSD
    # 相似度
    coss = [1-cosine(temp.iloc[:,i], temp['1']) for i in range(6)]
    res1.append([len(temp),coss])

# 2. RT tolerance
res2 = []
sn = 0
df_rt1 = pd.read_table("SONAR_100/RT_tolerance0.025.txt",skiprows=4)
df_rt2 = pd.read_table("SONAR_100/RT_tolerance0.1.txt",skiprows=4)
for d in [df_rt1,df,df_rt2]:
    temp = d[d['S/N average']>sn].iloc[:,-8:]
    temp['1'] = temp.iloc[:,:6].mean(axis=1)  # 重新计算均值
    temp['1.1'] = temp.iloc[:,:6].std(axis=1)  # 重新计算标准差
    coss = [1-cosine(temp.iloc[:,i], temp['1']) for i in range(6)]
    res2.append([len(temp),coss])
    print(res2)
    
# 3. MS1 tolerance
res3 = []
sn = 0
df_ms1 = pd.read_table("SONAR_100/MS1_tolerance0.005.txt",skiprows=4)
df_ms2 = pd.read_table("SONAR_100/MS1_tolerance0.025.txt",skiprows=4)
for d in [df_ms1,df,df_ms2]:
    temp = d[d['S/N average']>sn].iloc[:,-8:]
    temp['1'] = temp.iloc[:,:6].mean(axis=1)  # 重新计算均值
    temp['1.1'] = temp.iloc[:,:6].std(axis=1)  # 重新计算标准差
    coss = [1-cosine(temp.iloc[:,i], temp['1']) for i in range(6)]
    res3.append([len(temp),coss])
    print(res3)