import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

def ms2_coverage(ms2):
    ms2 = ms2.split(" ")
    ms2 = pd.DataFrame([m.split(":") for m in ms2]).dropna()
    ms2.columns = ['mz','intensity']
    return ms2



def radarplot(rdata):
    feature = rdata.columns
    values = rdata.values
    angles=np.linspace(0, 2*np.pi,len(feature), endpoint=False)
    angles=np.concatenate((angles,[angles[0]]))
    feature = np.concatenate((feature,[feature[0]]))
    
    fig = plt.figure(figsize=(10,8),dpi=150)
    ax = fig.add_subplot(111, polar=True)
    vecs = [np.concatenate([values[i,:],[values[i,:][0]]]) for i in range(rdata.shape[0])]
    
    for i in range(len(vecs)):
        v = vecs[i]
        label = rdata.index[i]
        ax.plot(angles, v, 'o-', linewidth=2,label=label)
        ax.fill(angles, v, alpha=0.25)
        ax.set_thetagrids(angles * 180/np.pi, feature)
        ax.set_rlim(0, 1)
    # ax.set_ylim(0,ylim_max)
    # plt.title('DDA DIA comparison')
    plt.legend(loc='upper right')
    # ax.grid(True)
    plt.show()

plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['xtick.labelsize'] = 15
plt.rcParams['ytick.labelsize'] = 15
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.labelsize'] = 18
# 383.3 左右有残留;22min后提出
knock = False
knockmzlist = [383.351,384.351,385.351]

FEATS = []
MS2COV = []
SN = []
QUANT = []
MSQ = []
fill = 0.5
snt = 10
for SONAR in [True,False]:
    if SONAR:
        data = pd.read_table(r'预处理数据\SONAR_mse.txt',skiprows=4)
        
        col_list = [f'LZM230110-{i}A' for i in range(38,44)]
    else:
        data = pd.read_table(r'预处理数据\JMD6.txt',skiprows=4)
        col_list = [f'LZM230110-{i}A' for i in [20,33,34,35,36,37]]
    data = data[(data['Fill %']>=fill)&(data['S/N average']>=snt)].reset_index(drop=True)
    data = data.dropna(subset=['MS/MS spectrum'])
    data['ms2cov'] = data['MS/MS spectrum'].apply(lambda x:len(x.split(' ')))
    ms2cov = pd.concat([ms2_coverage(i)['mz'] for i in data['MS/MS spectrum']]).reset_index(drop=True)
    ms2cov = ms2cov.astype(float).round(1)
    ms2cov = ms2cov.drop_duplicates()
    num_feat = data['1']
    # ms2_cov = data['ms2cov'].sum()
    sn = data['S/N average']
    
    if knock :
        for m in knockmzlist:
            delta = abs(data['Average Mz'] - m)
            data = data[delta > 0.01]
    
    t_mat = data[col_list].values

    rsd = data['1.1']/data['1']
    corr = np.corrcoef(t_mat.T)
    sns.set_theme(rc={"figure.dpi": 150,
                      'figure.figsize': [10,8],
                      'legend.fontsize': 5})
    sns.heatmap(corr,annot=True,cmap='Blues',annot_kws={'fontsize':24},
                xticklabels=[f'MSe_{i}' if not SONAR else f'SONAR_{i}' for i in range(1,7)],
                yticklabels=[f'MSe_{i}' if not SONAR else f'SONAR_{i}' for i in range(1,7)],
                vmax=1,vmin=0.8)
    plt.title('MSE Correlation' if not SONAR else 'SONAR correlation')
    
    score = data['Total score']/data['ms2cov']
    # quant = min(rsds)
    quant = 1-rsd
    FEATS.append(num_feat)
    MS2COV.append(ms2cov)
    SN.append(sn)
    QUANT.append(quant)
    MSQ.append(score)
 
rdata = pd.DataFrame({'Features':[len(f) for f in FEATS],
                      'MS2 Coverage':[len(m) for m in MS2COV],
                      'S/N':[s.mean() for s in SN],
                      'RSD':[q.mean() for q in QUANT],
                      'MS2 quality':[s.mean() for s in MSQ]})

rdata = rdata.apply(lambda x: x/max(x))
rdata.index = ['SONAR','MSE']
rdata.to_csv('radar_msesonar.csv',index=False)
radarplot(rdata)


sns.violinplot(FEATS)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('Feature area distribution')
sns.violinplot(MSQ)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('MS2 quality score distribution')
sns.violinplot(SN)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('S/N score distribution')
sns.violinplot(QUANT)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('RSD score distribution')
# for ms2coverage
set1 = set(MS2COV[0])
set2 = set(MS2COV[1])
n_ = set1.intersection(set2)
