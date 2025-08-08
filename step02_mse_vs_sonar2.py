import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial.distance import pdist
import re 
from matplotlib_venn import venn2

def ms2_coverage(ms2):
    ms2 = ms2.split(" ")
    ms2 = pd.DataFrame([m.split(":") for m in ms2]).dropna()
    ms2.columns = ['mz','intensity']
    return ms2



def radarplot(rdata):
    plt.rcParams['ytick.labelsize'] = 16
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['legend.fontsize'] = 16
    feature = rdata.columns
    values = rdata.values
    angles=np.linspace(0, 2*np.pi,len(feature), endpoint=False)
    angles=np.concatenate((angles,[angles[0]]))
    feature = np.concatenate((feature,[feature[0]]))
    
    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    vecs = [np.concatenate([values[i,:],[values[i,:][0]]]) for i in range(rdata.shape[0])]
    
    for i in range(len(vecs)):
        v = vecs[i]
        label = rdata.index[i]
        ax.plot(angles, v, 'o-', linewidth=2,label=label)
        ax.fill(angles, v, alpha=0.25)
        ax.set_thetagrids(angles * 180/np.pi, feature)
        ax.set_rlim(0, 1)
        ax.set_xticks([])
    # ax.set_ylim(0,ylim_max)
    # plt.title('DDA DIA comparison')
    # plt.legend(loc='best')
    # ax.grid(True)
    plt.tight_layout()
    plt.show()

plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['xtick.labelsize'] = 15
plt.rcParams['ytick.labelsize'] = 15
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.labelsize'] = 18
# 383.3 左右有残留;22min后提出
knock = 1
knockmzlist = [325.182,339.202,297.153,311.169]

FEATS = []
V_FEATS = []
MS2COV = []
MS2COV_R = []
SN = []
QUANT = []
MSQ = []
fill = 0.0
snt = 0
for SONAR in [True,False]:
    if SONAR:
        data = pd.read_table(r'原始数据\SONAR_100.txt',skiprows=4)
        # 剔除4号异常样本
        col_list = [f'LZM230213-{i}A' for i in [33,34,35,37,38]]
    else:
        data = pd.read_table(r'原始数据\JMD6_100.txt',skiprows=4)
        col_list = [f'LZM230213-{i}A' for i in [20,27,28,30,31]]
    data = data[data['Average Rt(min)']<=25]
    data = data[(data['Fill %']>=fill)&(data['S/N average']>=snt)].reset_index(drop=True)
    innerSD = data[(abs(data['Average Rt(min)']-3.35)<0.1)&(abs(data['Average Mz']-321.007)<0.01)]
    for k in col_list:
        data[k]/=innerSD[k].values
    data['1'] = data[col_list].mean(axis=1) # 重置均值
    data['1.1'] = data[col_list].std(axis=1)#重置std
    # 统计有效特征数
    featid = data['Alignment ID']
    featcorrid = [re.findall('\d+', str(x)) for x in list(data['Post curation result'])]
    featid = [[str(x)]*len(y) for x,y in zip(list(featid),featcorrid)]
    featpairs = [[i,j] for x,y in zip(featid,featcorrid) for i,j in zip(x,y)]
    featpairs = pd.DataFrame([set(i) for i in featpairs]).drop_duplicates()
    validfeats = (len(data) - (len(featpairs) - len(set(featpairs[0]))))/len(data)
    # 
    data = data.dropna(subset=['MS/MS spectrum'])
    data['ms2cov'] = data['MS/MS spectrum'].apply(lambda x:len(x.split(' ')))
    ms2cov = [ms2_coverage(i)['mz'] for i in data['MS/MS spectrum']]
    _ = [i for i in ms2cov if len(i)>0] # 记录有二级碎片的特征数目
    ms2cov_ratio = len(_)/len(ms2cov)
    ms2cov = pd.concat(ms2cov).reset_index(drop=True)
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
    # corr = np.corrcoef(t_mat.T)
    dist = 1-np.array([pdist(t_mat.T[[i,j]],'cosine') for i in range(t_mat.shape[1]) for j in range(t_mat.shape[1])])
    dist = dist.reshape(t_mat.shape[1],t_mat.shape[1])
    plt.figure()
    sns.set_theme(rc={"figure.dpi": 150,
                      'figure.figsize': [10,8],
                      'legend.fontsize': 5})
    sns.heatmap(dist,annot=True,cmap='Blues',annot_kws={'fontsize':24},
                xticklabels=[f'MSe_{i}' if not SONAR else f'SONAR_{i}' for i in range(1,6)],
                yticklabels=[f'MSe_{i}' if not SONAR else f'SONAR_{i}' for i in range(1,6)],
                vmax=1,vmin=0.9)
    plt.title('MSE Correlation' if not SONAR else 'SONAR correlation')
    
    score = data['Total score']/data['ms2cov']
    # quant = min(rsds)
    quant = 1-rsd
    FEATS.append(num_feat)
    MS2COV.append(ms2cov)
    MS2COV_R.append(ms2cov_ratio)
    SN.append(sn)
    QUANT.append(quant)
    MSQ.append(score)
    V_FEATS.append(validfeats)
 
rdata = pd.DataFrame({'Features':[len(f) for f in FEATS],
                      # 'MS2 Coverage':[len(m) for m in MS2COV], 
                      'MS2 Variety':[len(m) for m in MS2COV], # 改名为 MS2_variety
                      # 'S/N':[s.mean() for s in SN],
                      'MS2 Coverage':MS2COV_R, # AC 文献中定义的 ms2 coverage
                      'Valid Feats %':V_FEATS,
                      'RSD':[q.mean() for q in QUANT],
                      'MS2 quality':[s.mean() for s in MSQ]})

rdata.to_csv('step02结果/radar_msesonar.csv',index=False)
rdata = rdata.apply(lambda x: x/max(x))
rdata.index = ['SONAR','MSE']

radarplot(rdata)
plt.savefig("step02结果/radarplot2",dpi=300)
plt.close()



plt.subplot(2,2,1)
sns.violinplot(FEATS)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('Feature area distribution')
plt.subplot(2,2,2)
sns.violinplot(MSQ)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('MS2 quality score distribution')
plt.subplot(2,2,3)

sns.violinplot(QUANT)
plt.xticks([0,1],['SONAR','MSE'])
plt.title('RSD score distribution')
plt.subplot(2,2,4)
# sns.violinplot(SN)
# plt.xticks([0,1],['SONAR','MSE'])
# plt.title('S/N score distribution')

# for ms2coverage
# plt.set_cmap('Dark2')
set1 = set(MS2COV[0])
set2 = set(MS2COV[1])
n_ = set1.intersection(set2)
print(f"MSE set {len(set1)}\t SONAR set {len(set2)} \t Comment set {len(n_)}")
venn2([set2,set1],set_labels=['',''],alpha=.8,set_colors=('peru','b'))
plt.title('MS2 Coverage')
plt.savefig("step02结果/dst",dpi=300)
plt.close()


# MS 分布图 ------------------------------------------------
knockmzlist = [0]
plt.figure(figsize=(8,6),dpi=150)
SONAR = pd.read_table(r'原始数据\SONAR_100.txt',skiprows=4)
for m in knockmzlist:
    delta = abs(SONAR['Average Mz'] - m)
    SONAR = SONAR[delta > 0.01]
sns.distplot(SONAR['Average Mz'],label="SONAR")
MSE = pd.read_table(r'原始数据\JMD6_100.txt',skiprows=4)
for m in knockmzlist:
    delta = abs(SONAR['Average Mz'] - m)
    SONAR = SONAR[delta > 0.01]
sns.distplot(MSE['Average Mz'],label="MSE")
plt.legend()
plt.savefig("step02结果/MS1_dist",dpi=300)

# MS 韦恩图
count = 0
for i in range(SONAR.shape[0]):
    rt = SONAR.iloc[i]['Average Rt(min)']
    mz = SONAR.iloc[i]['Average Mz']
    temp1 = abs(MSE['Average Rt(min)']-rt) <0.1
    temp2 = abs(MSE['Average Mz']-mz)<0.01
    temp = temp1*temp2
    if sum(temp) > 0:
        count += 1
print(f"SONAR特征{len(SONAR)-count},MSE特征{len(MSE)-count},共有特征{count}")
    

# MS2 分布图
plt.figure(figsize=(8,6),dpi=150)
sns.distplot(MS2COV[0],label='SONAR')
sns.distplot(MS2COV[1],label='MSE')
plt.legend()
plt.savefig("step02结果/MS2_dist",dpi=300)


plt.figure(figsize=(8,6),dpi=150)

sns.distplot(MSQ[0])
sns.distplot(MSQ[1])