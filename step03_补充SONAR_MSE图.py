import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial.distance import pdist
import re 
from matplotlib_venn import venn2

def get_ms2(ms2):
    ms2 = ms2.split(" ")
    ms2 = pd.DataFrame([m.split(":") for m in ms2]).dropna()
    ms2.columns = ['mz','intensity']
    return ms2


def plot_ms2(df,savepath=None,matched=None):
    """
    Parameters
    ----------
    df : pre_ms2 处理过的ms2_list元素
    savepath : TYPE, optional
        DESCRIPTION. The default is None.
    matched : matched m/z of the fragments
    Returns
    -------
    graph

    """
    df = df.sort_values(by="intensity",ascending=False).reset_index(drop=True)
    x = df['mz']
    if matched is not None:
        highlights = [min(abs(i - matched)) < 0.01 for i in list(x)] # 10mDa 的阈值
    else:
        highlights = [False] * len(x)

    y = df['intensity']/abs(df['intensity'].sum())*100
    x_h = x[highlights]
    y_h = y[highlights]
    
    n_matched = sum(highlights)
    matched_intensity = sum(y_h)
    fig,ax = plt.subplots(dpi=100,figsize=(18,4))
    for i in range(len(x)):
        x_ = x[i]
        y_ = y[i]
        plt.vlines(x_,0,y_,colors='b',alpha=0.7)
        if i < 10:
            plt.text(x_-1,max(y)*1.05,str(x_),rotation=90)
    for x_,y_ in zip(x_h,y_h):    
        plt.vlines(x_,0,y_,colors='r',alpha=0.3,linewidth=10)
    plt.ylim(0,1.1*max(y))
    plt.xlim(5,1.1*max(x))
    # plt.xlabel('m/z',fontproperties='Arial',size=25,weight='bold')
    # plt.ylabel('Relative abundance (%)',fontproperties='Arial',size=25,weight='bold')
    plt.xticks(fontproperties='Arial',size=24,weight='bold') 
    plt.yticks(fontproperties='Arial',size=24,weight='bold')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.title(f"peaks{n_matched},inten{matched_intensity}")
    if savepath:
        plt.savefig(savepath)
        plt.close()

plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['xtick.labelsize'] = 15
plt.rcParams['ytick.labelsize'] = 15
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.labelsize'] = 18
# 383.3 左右有残留;22min后提出
knock = 0
knockmzlist = [325.182,339.202,297.153,311.169]

# # 1. 读入标品数据
# standards = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\25min标准品.xlsx')
# # 直接按列名取会报错
# ref_rt = standards.iloc[:,6]
# ref_mz = standards.iloc[:,3]


# fill = 0.0
# snt = 10
# for SONAR in [True,False]:
#     if SONAR:
#         data = pd.read_table(r'原始数据\SONAR_100.txt',skiprows=4)
#         # 剔除4号异常样本
#         col_list = [f'LZM230213-{i}A' for i in [33,34,35,37,38]]
#     else:
#         data = pd.read_table(r'原始数据\JMD6_100.txt',skiprows=4)
#         col_list = [f'LZM230213-{i}A' for i in [20,27,28,30,31]]
#     data = data[data['Average Rt(min)']<=22]
#     data = data[(data['Fill %']>=fill)&(data['S/N average']>=snt)].reset_index(drop=True)
    
#     for i in range(standards.shape[0]):
#         # rt误差小于0.1 mz误差小于0.01认为是同一个化合物
#         temp = (abs(data['Average Rt(min)'] - ref_rt[i])<=0.1)&(abs(data['Average Mz']-ref_mz[i])<=0.01)
#         name = standards.iloc[:,0][i] 
#         ms2 = data[temp]
#         if len(ms2) > 0:
#             ms2 = ms2.sort_values(by='1',ascending=False).reset_index() # 如果有多个匹配，取第一个
#             ms2 = ms2["MS/MS spectrum"][0]
#             ms2 = get_ms2(ms2)
#             ms2 = ms2.applymap(lambda x:eval(x)) # str 转 float
#             # 画图保存
#             plot_ms2(ms2,savepath=f'step03结果/{SONAR}_{name}_{len(ms2)}')
            
            


SONAR = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\中药数字样本\step01结果\uniqueSONAR_100.xlsx')
ref_SONAR = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\中药数字样本\step01结果\uniquestandards_mse.xlsx')
MSE = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\中药数字样本\step01结果\uniqueJMD6_100.xlsx')
ref_MSE = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\中药数字样本\step01结果\uniquestandards_mse.xlsx')
for i in range(SONAR.shape[0]):
    name = SONAR['Name'][i] 
    ms2 = SONAR["MS/MS spectrum"][i]
    ms2 = get_ms2(ms2)
    ms2 = ms2.applymap(lambda x:eval(x)) # str 转 float
    ms2.to_csv(f'step03结果/SONAR_{name}_{len(ms2)}.csv',index=False)
    ref_ms2 = ref_SONAR[ref_SONAR['Name'] == name]['MS/MS spectrum']
    if len(ref_ms2)>0:
        ref_ms2 = ref_ms2.values[0]
        ref_ms2 = get_ms2(ref_ms2)
        ref_ms2 = ref_ms2.applymap(lambda x:eval(x)) # str 转 float
        # ms2['intensity'] = ms2['intensity'].apply(lambda x:np.sqrt(x)) # 取个对数，多看点碎片
    else:
        print("SONAR",name)
        continue
    # 画图保存
    plot_ms2(ms2,savepath=f'step03结果/SONAR_{name}_{len(ms2)}',matched=ref_ms2['mz'])
    
for i in range(MSE.shape[0]):
    name = MSE['Name'][i] 
    ms2 = MSE["MS/MS spectrum"][i]
    ms2 = get_ms2(ms2)
    ms2 = ms2.applymap(lambda x:eval(x)) # str 转 float
    ms2.to_csv(f'step03结果/MSE_{name}_{len(ms2)}.csv',index=False)
    ref_ms2 = ref_MSE[ref_MSE['Name'] == name]['MS/MS spectrum']
    if len(ref_ms2)>0:
        ref_ms2 = ref_ms2.values[0]
        ref_ms2 = get_ms2(ref_ms2)
        ref_ms2 = ref_ms2.applymap(lambda x:eval(x)) # str 转 float
        # ms2['intensity'] = ms2['intensity'].apply(lambda x:np.sqrt(x)) # 取个对数，多看点碎片
    else:
        print("MSE",name)
        continue
    # 画图保存
    plot_ms2(ms2,savepath=f'step03结果/MSE_{name}_{len(ms2)}',matched=ref_ms2['mz'])



# In[] 注释分子网络，画二级谱图

metabolites = pd.read_excel(r'D:\科研\毕业论文\寿仙谷\中药数字化样本制备技术\25min鉴定结果.xlsx')
ref_rt = metabolites["RT"]
ref_mz = metabolites.iloc[:,-1]


id1 = 2
MSE = pd.read_table(r"G:\WatersData\LZ230214.PRO\abf文件\分子网络\node-{}.txt".format(str(id1)))

names = []
for i in range(MSE.shape[0]):
    # rt误差小于0.1 mz误差小于0.01认为是同一个化合物
    ID = MSE["ID"][i]
    temp = (abs(MSE['Rt'][i] - ref_rt)<=0.1)&(abs(MSE['Mz'][i]-ref_mz)<=0.01)
    ms1 = MSE["Ms1"][i]
    ms1 = get_ms2(ms1)
    ms1 = ms1.applymap(lambda x:eval(x))
    plot_ms2(ms1,savepath=f'G:/WatersData/LZ230214.PRO/abf文件/分子网络/MS1_plot/{id1}/{ID}')
    
    ms2 = MSE["Ms2"][i]
    ms2 = get_ms2(ms2)
    ms2 = ms2.applymap(lambda x:eval(x)) # str 转 float
    # 画图保存
    plot_ms2(ms2,savepath=f'G:/WatersData/LZ230214.PRO/abf文件/分子网络/MS2_plot/{id1}/{ID}')
    matched = metabolites[temp] # 匹配子表
    if len(matched) > 0:
        # matched = matched.sort_values(by='Size',ascending=False).reset_index() 
        names.append(matched.iloc[0])
    else:
        names.append(pd.Series())

res = pd.concat(names,axis=1).T.reset_index()
res = pd.concat([MSE,res],axis=1)
res.to_excel(r"G:\WatersData\LZ230214.PRO\abf文件\分子网络\MSE_2112.xlsx".format(),index=False)


id2 = 2086
SONAR = pd.read_table(r"G:\WatersData\LZ230214.PRO\abf文件\分子网络\node-{}.txt".format(id2))

names = []
for i in range(SONAR.shape[0]):
    # rt误差小于0.1 mz误差小于0.01认为是同一个化合物
    ID = SONAR["ID"][i]
    temp = (abs(SONAR['Rt'][i] - ref_rt)<=0.1)&(abs(SONAR['Mz'][i]-ref_mz)<=0.01)
    ms2 = SONAR["Ms2"][i]
    ms2 = get_ms2(ms2)
    ms2 = ms2.applymap(lambda x:eval(x)) # str 转 float
    # 画图保存
    plot_ms2(ms2,savepath=f'G:/WatersData/LZ230214.PRO/abf文件/分子网络/MS2_plot/{id2}/{ID}')
    matched = metabolites[temp] # 匹配子表
    if len(matched) > 0:
        # matched = matched.sort_values(by='Size',ascending=False).reset_index() 
        names.append(matched.iloc[0])
    else:
        names.append(pd.Series())

res = pd.concat(names,axis=1).T.reset_index()
res = pd.concat([SONAR,res],axis=1)
res.to_excel(r"G:\WatersData\LZ230214.PRO\abf文件\分子网络\SONAR_{}.xlsx".format(id2),index=False)
