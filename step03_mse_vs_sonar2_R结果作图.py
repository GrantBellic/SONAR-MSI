import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine,correlation
import re 


# R 脚本生产的文件
path = r'G:\WatersData\LZ230214.PRO\xmlfiles\SONAR2\origin'
fnames = os.listdir(path)

peakwidth = [[1,60],[5,60],[10,60],[20,60],[30,60]]
snthresh = [0,2,5,10,20]
noise = [0,10,20,30,50]

# define default parameters
sn = 2
n = 0
pk = [5,60]
res1 = []
for pk in peakwidth:
    df = pd.read_csv(os.path.join(path,f'featsp_{pk[0]}sn{sn}n_{n}bs_0.5.csv'))
    df = df.fillna(0)
    res1.append(df)

sn = 2
n = 0
pk = [5,60]
res2 = []
for sn in snthresh:
    df = pd.read_csv(os.path.join(path,f'featsp_{pk[0]}sn{sn}n_{n}bs_0.5.csv'))
    df = df.fillna(0)
    res2.append(df)
sn = 2
n = 0
pk = [5,60]    
res3 = []
for n in noise:
    df = pd.read_csv(os.path.join(path,f'featsp_{pk[0]}sn{sn}n_{n}bs_0.5.csv'))
    df = df.fillna(0)
    res3.append(df)
    
    
# fig1 参数波动画图
plt.style.use("seaborn")
i = 0
params = [[p[0]for p in peakwidth],snthresh,noise]
fig1,axis1 = plt.subplots(1,3,figsize=(12,4))
fig1.dpi=300
for res,p in zip([res1,res2,res3],params):
    n_features = [len(f) for f in res]
    axis1[i].scatter(p,n_features,color='k',alpha=.8)
    i+=1
fig1.savefig("SONAR_params")

# fig2 半定量夹角余弦相似度画图
i = 0
params = [[p[0]for p in peakwidth],snthresh,noise]
fig2,axis2 = plt.subplots(1,3,figsize=(12,4))
fig2.dpi=200
for res,p in zip([res1,res2,res3],params):
    sim_mat = []
    for d in res:
        d = d.iloc[:,4:].values 
        d_mean = d.mean(axis=1) # 各谱图均值
        cor = [1-cosine(d_mean,x) for x in d.T] # 夹角余弦
        sim_mat.append(cor)
    sns.heatmap(np.array(sim_mat).T,yticklabels=[f'{i}' for i in range(1,7)],
                xticklabels=p,
                annot=True,ax=axis2[i],cmap='Greens')
    i+=1

fig2.savefig("SONAR_params2")
