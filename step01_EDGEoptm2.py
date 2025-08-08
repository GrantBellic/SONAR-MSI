"""
将Waters所获取的标准品数据经MS-DIAL转为txt后与初始送样标准品表比对
"""
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd
import re 
import os


def cal_exactmass(formula):
    massmap = {"C":12.000000,
               "H":1.007825,
               "O":15.994915,
               "N":14.003074,
               }
    elements = re.findall('([A-Z][a-z]*)', formula)
    x = [e in ['C','H','O','N'] for e in elements]
    if not False in x:
        formula_p = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
        vec1 = np.zeros(len(elements))
        vec2 = np.zeros(len(elements))
        for i in range(len(formula_p)):
            ele = formula_p[i][0]
            num = formula_p[i][1]
            
            if num == '':
                num = 1
            else:
                num = int(num)
            vec1[i] = massmap[ele]
            vec2[i] = num
        return np.dot(vec1,vec2)
    else:
        return  0
    

def writemsp(df,mode,outpath,sep=False):    
    """
    A是feature table B是对应的二级数据list，输出文本
    """
    def table2msp(df,mode):
        df = df.copy()
        def get_ms(ms_,maxlen):
            ms_list = []
            for m in ms_:
                if type(m) is str:
                    m = m.split(" ")
                    m = [x.split(":") for x in m]
                    temp = pd.DataFrame(m)
                    temp.columns = ['mz','intensity']
                    temp = temp.astype(float)
                    temp['intensity'] = temp['intensity']/temp['intensity'].max()*1000
                    temp['intensity'] = temp['intensity'].astype(int)
                    temp = temp[temp['intensity']>0]
                    temp = temp.sort_values(by='intensity',
                                            ascending=False).reset_index(drop=True)
                    if maxlen:
                        temp = temp.iloc[:maxlen,:]
                    ms_list.append(temp)
                else:
                    ms_list.append(pd.DataFrame(columns=['mz','intensity'])) 
            return ms_list
        
        ms_list = get_ms(df['MS/MS spectrum'],maxlen=0)
        
        available_columns = ['Name','MZ','RT','Adducts',
                             'SMILES','FORMULA']
        df = df[available_columns]
        df.columns = ['NAME','PRECURSORMZ','RETENTIONTIME',
                      'PRECURSORTYPE','SMILES','FORMULA']
        df['INCHIKEY'] = ''
        df['CCS'] = [0]*len(df)
        df['IONMODE'] = [mode]*len(df)
        df['INSTRUMENTTYPE'] = ['q-tof']*len(df)
        df['INSTRUMENT'] = ['Waters']*len(df)
        df['COLLISIONENERGY'] = ['40']*len(df)
        df['Num Peaks'] = [len(m) for m in ms_list]
        return df,ms_list 
    
    A,B = table2msp(df, mode)
    s= ''
    for i in range(len(A)):
        a1 = A.iloc[i]
        for k in list(a1.keys()):
            s += "{}: {}\n".format(k,a1[k])
        b1 = B[i].astype(str)
        for j in range(len(b1)):
            s += "{}\t{}\n".format(b1.iloc[j][0],b1.iloc[j][1])
        
        s += '\n'
        if sep:
            outpath_ = outpath.replace('.msp',f'{i}.msp')
            with open(outpath_,'w',encoding="utf-8") as w:
                w.write(s)
                w.close()
            s = ''
            
    with open(outpath,'w',encoding="utf-8") as w:
        w.write(s)
        w.close()
        
def match_standards(pepmass,rt,mDa,rt_thresh,ref_table,mode="-"):
    H_1 = 1.007825
    K_39 = 38.963708
    Na_23 =  22.989770
    NH4 = 18.034374
    Cl_35 = 34.968853
    CHO2 = 44.997655
    H3O = 19.018385
    HO = 17.002735
    C2H3O2 = 59.013305
    res = pd.DataFrame()
    ref_exms = ref_table['Neutral mass (Da)']
    ref_rt = ref_table['RT']
    if mode == "+":
        Adducts = [-HO,Na_23,NH4,H_1]
        Adducts_name = ["-H2O+H","Na","NH4","H"]
        charge = 1
    elif mode == "-":
        Adducts = [CHO2,-Cl_35,-H_1,-H_1,-H3O]
        Adducts_name = ['FA','Cl','H','2M-H','H3O']
        charge = -1
    idx = 0
    for a,aa in zip(Adducts,Adducts_name):
        exms = pepmass-a
        if aa == "2M-H":
            exms = exms/2
        for i in range(len(ref_exms)):
            if abs(exms-ref_exms[i]) <= mDa/1000 or abs(exms-ref_exms[i])/ref_exms[i]<10e-6:
                if abs(rt-ref_rt[i])<=rt_thresh:
                    temp = ref_table.iloc[i].copy()
                    temp['adduct'] = aa
                    temp['rtscore'] = np.exp(-0.5*(rt-ref_rt[i])**2)
                    res = res.append(temp,ignore_index=True)
    return res

def cal_content(df1,df2,y,volume,deg=1):
    coeffs = [np.polyfit(x,y,deg) for x in df1.values]
    if deg == 1:
        y_pred = np.array([x*c[0]+c[1] for x,c in zip(df1.values,coeffs)])
        contents = [x*c[0]+c[1] for x,c in zip(df2.values,coeffs)]
    elif deg == 2:
        y_pred = np.array([x*x*c[0]+x*c[1]+c[2] for x,c in zip(df1.values,coeffs)])
        contents = [x*x*c[0]+x*c[1]+c[2] for x,c in zip(df2.values,coeffs)]
    r2 = [r2_score(y,y_) for y_ in y_pred]
    res = pd.DataFrame(contents,columns=df2.columns)
    res = res * volume
    res['coeffs'] = coeffs
    res['r2'] = r2
    return res
def cal_content2(df1,df2):
    
    return res
    


params = {'+':['pos','POS','+'],
          '-':['neg','NEG','-']}
mode = '-'
txt_path = r'./原始数据'
f_names = os.listdir(txt_path)
calibration = 0.0 # 是否需要用脚本校正，目前数据是masslynx校正过的所以此处值为0
fill = .0
for f in f_names:
    data = pd.read_table(os.path.join(txt_path,f),skiprows=4)
    # data.to_excel(os.path.join('xlsx数据','origin'+f.replace('txt','xlsx')),index=False)
    data.to_excel(os.path.join("step01结果",'origin'+f.replace('txt','xlsx')),index=False)
    data = data[data['Fill %']>=fill].reset_index(drop=True)
    ref_table = pd.read_excel('25min标准品.xlsx')
    ao = []
    for i in range(len(data)):
        temp = match_standards(data['Average Mz'][i]-calibration,data['Average Rt(min)'][i],5,.2,ref_table,mode=mode)
        if len(temp) > 0:
            for j in range(len(temp)):
                ao.append(data.iloc[i].append(temp.iloc[j]))
    ao = pd.concat(ao,axis=1).T
    ao = pd.concat([ao.iloc[:,:7],ao.iloc[:,23:]],axis=1)
    if "1" in ao:
        ao = ao.sort_values(by=['1','rtscore'],ascending=False)
    else:
        ao = ao.sort_values(by=['LZM230213-32A','rtscore'],ascending=False)
    if not os.path.exists(os.path.join("step01结果",f.replace('txt','xlsx'))):
        pass
    # ao.to_excel(os.path.join('xlsx数据',f.replace('txt','xlsx')),index=False)
    ao.to_excel(os.path.join("step01结果",f.replace('txt','xlsx')),index=False)
    unique_ao = ao.drop_duplicates(subset=['Average Mz','Average Rt(min)'])
    unique_ao = unique_ao.drop_duplicates(subset=['Name'])
    # unique_ao.to_excel(os.path.join('xlsx数据','unique'+f.replace('txt','xlsx')),index=False)
    unique_ao.to_excel(os.path.join("step01结果",'unique'+f.replace('txt','xlsx')),index=False)

# df = pd.read_table('原始数据/standards.txt')
# standards = writemsp(df, 'NEG', 'standards.msp')
# In[] fig1 optimization
origin_features = pd.read_excel('xlsx数据/originEDGEoptm17_100.xlsx')
unique_ao = pd.read_excel('xlsx数据/uniqueEDGEoptm17_100.xlsx')
V1 = np.array([34.79002079,
34.79046953,
34.76052167,
35.04541139,
34.91895971,
])
V2 = np.array([33.91204195,
34.13733719,
34.89957914,
34.49697779,
34.91933687,
])
V3 = np.array([10.55140578,
19.62289979,
29.7955356,
44.22125976,
53.94171728,
])
cols1 = ['LZM230213-4A','LZM230213-5A','LZM230213-6A','LZM230213-7A','LZM230213-8A']
cols2 = ['LZM230213-9A','LZM230213-10A','LZM230213-11A','LZM230213-19A','LZM230213-12A']
cols3 = ['LZM230213-13A','LZM230213-14A','LZM230213-15A','LZM230213-16A','LZM230213-17A']
group1 = unique_ao[cols1]
group2 = unique_ao[cols2]
group3 = unique_ao[cols3]
group1.index = unique_ao['Name']
group2.index = unique_ao['Name']
group3.index = unique_ao['Name']

group1 = group1.T
group2 = group2.T
group3 = group3.T
group1 = group1.apply(lambda x:x/group1['Chloramphenicol']*V1)
group2 = group2.apply(lambda x:x/group2['Chloramphenicol']*V2)
group3 = group3.apply(lambda x:x/group3['Chloramphenicol']*V3)

group1 = group1/group1.max(axis=0)
group2 = group2/group2.max(axis=0)
group3 = group3/group3.max(axis=0)

def plot_trend(df,x,kwd):
    sns.set_theme(style="darkgrid")
    sns.set_theme(rc={"figure.dpi": 150,
                      'figure.figsize': [12,6],
                      'legend.fontsize': 5})
    fig,axes = plt.subplots(3,6)
    plt.subplots_adjust(hspace=0.2,left=0.1,right=0.9,top=0.9,bottom=0.1,wspace=0.4)
    if 'Chloramphenicol' in df:
        df = df.drop(columns=['Chloramphenicol'])
    for i in range(axes.shape[0]):
        for j in range(axes.shape[1]):
            idx = i*6+j
            if  idx <= 15:
                y = df.iloc[:,idx]
                coeff = np.polyfit(x,y,1)
                axes[i,j].plot(x,x*coeff[0]+coeff[1],'--')
                axes[i,j].scatter(x,y,color='b',alpha=0.5)
                axes[i,j].set_title(df.columns[idx])
                if idx <= 11:
                    axes[i,j].set_xticks(x,'')
                # else:
                #     axes[i,j].set_xlabel('Temperature')
                axes[i,j].set_ylim((0,1.1))
            elif idx <=17:
                y = df.iloc[:,idx]
                coeff = np.polyfit(x,y,1)
                axes[i,j].plot(x,x*coeff[0]+coeff[1],'--',c='g')
                axes[i,j].scatter(x,y,color='g',alpha=0.5)
                axes[i,j].set_title(df.columns[idx])
                # axes[i,j].set_xlabel('Temperature')
    fig.suptitle(f'Effect of {kwd} on extract characteristics',fontsize='xx-large')

thresh = 2000
group11 = origin_features[cols1]>thresh
group22 = origin_features[cols2]>thresh
group33 = origin_features[cols3]>thresh
x11 = [sum(group11[k]) for k in group11]
x22 = [sum(group22[k]) for k in group22]
x33 = [sum(group33[k]) for k in group33]
group1['Features'] = x11
group2['Features'] = x22
group3['Features'] = x33
group1['Solid Content'] = [0.018041095,
0.018470842,
0.02025077,
0.024957639,
0.021017975,
]
group2['Solid Content'] = [0.008179769,
0.013807777,
0.0161559,
0.026913821,
0.027112837,
]
group3['Solid Content'] = [0.014961101,
0.015987714,
0.022926422,
0.028836651,
0.030541571,
]
# plt.subplot(1,3,1)
# plt.scatter(x1,x11)
# plt.subplot(1,3,2)
# plt.scatter(x2,x22)
# plt.subplot(1,3,3)
# plt.scatter(x3,x33)

x1 = np.array([2,4,6,8,10])
x2 = np.array([30,50,70,90,110])
x3 = np.array([10,20,30,40,50])
plot_trend(group1,x1,'time')
plot_trend(group2,x2,'temperature')
plot_trend(group3,x3,'volume')


# In[] fig2 count features and plot
thresh = 2000
sample_cols = ['LZM230213-20A','LZM230213-21A','LZM230213-22A',
                    'LZM230213-23A','LZM230213-24A','LZM230213-25A','LZM230213-26A']
origin_features = pd.read_excel('xlsx数据/originCF6USP_100.xlsx')
origin_features_ = origin_features[['1','2']] > thresh
num_feat = [sum(origin_features[k]) for k in origin_features_]
df = origin_features[['Average Rt(min)','Average Mz','1','2']].copy()
innerSD = df[(abs(df['Average Rt(min)']-3.35)<0.1)&(abs(df['Average Mz']-321.007)<0.01)]

origin_features['1'] = origin_features[sample_cols].mean(axis=1)
origin_features['2'] = origin_features[sample_cols[-1]]

df['1'] = df['1'].apply(lambda x:x/innerSD['1'])
df['2'] = df['2'].apply(lambda x:x/innerSD['2'])
df.columns = ['RT(min)','M/Z','EDGE','USP']
df['RTlevel'] = (df['RT(min)']//6.5).astype(int)
df['MZlevel'] = (df['M/Z']//200).astype(int)
sns.set_theme(rc={"figure.dpi": 300,
                  'figure.figsize': [12,10],
                  'legend.fontsize': 5})
sns.set_theme(style="darkgrid")
fig,axes = plt.subplots(len(set(df.MZlevel)),len(set(df.RTlevel)))
for i in sorted(set(df.MZlevel)):
    for j in sorted(set(df.RTlevel)):
        temp = df[(df['MZlevel']==i)&(df['RTlevel']==j)]
        if len(temp) > 0:
            sns.kdeplot(temp,x='EDGE',ax = axes[i-1,j],fill=True,alpha=0.5,color='darkorange')
            sns.kdeplot(temp,x='USP',ax = axes[i-1,j],fill=True,alpha=0.5,color='royalblue')
            axes[i-1,j].set_xlabel('')
            axes[i-1,j].set_ylabel('')
            axes[i-1,j].set_xticks([], [])
            axes[i-1,j].set_yticks([], [])
plt.savefig('featdist_kde.png')
plt.close()           
g = sns.JointGrid()
sns.scatterplot(df,x='RT(min)',y='M/Z',size='EDGE',alpha=1,sizes=(1,100),color='r',
                ax=g.ax_joint,legend=False)
sns.scatterplot(df,x='RT(min)',y='M/Z',size='USP',alpha=.5,sizes=(1,100),color='b',
                ax=g.ax_joint,legend=False)
sns.histplot(df,x='RT(min)',ax=g.ax_marg_x,kde=True,
              fill=True,alpha=0.5,linewidth=.5,line_kws={'linewidth':.5,'alpha':.8})
sns.histplot(df,y='M/Z',ax=g.ax_marg_y,kde=True,
              fill=True,alpha=0.5,linewidth=.5,line_kws={'linewidth':.5,'alpha':.8})
plt.tight_layout()
plt.savefig('step01结果/featdist_scatter.png')
plt.close()

# In[] fig3 plot 18 acids
"""
提取液体积来自
"""
volume = np.array([31.25316025,
32.05167427,
31.87938531,
32.11144476,
31.7339744,
31.77869476,
25
])
unique_ao = pd.read_excel('xlsx数据/uniqueCF6USP_100.xlsx')
unique_standard = pd.read_excel('xlsx数据/uniquestandards_100.xlsx')[['LZM230213-32A','Name','C']]
unique_standard = pd.pivot_table(unique_standard,index='Name')

samples = unique_ao[sample_cols].copy() # reproducibility samples
samples.index = unique_ao.Name
samples = pd.concat([samples,unique_standard],axis=1).dropna()
# 参考寿仙谷FC-样品峰面积/内标峰面积Ais/Acs=Ru 标准品峰面积/内标峰面积 Air/Acr=Rs
samples = samples.apply(lambda x:x/x['Chloramphenicol'])
# Ru*Rs * Cs , C的单位是ug/mL
samples = samples.apply(lambda x:x*samples['LZM230213-32A']*samples['C'])
samples = samples.iloc[:,:7]
# *V/M*100 药材都是2g
res = samples.copy()*volume/2000
gourp1_c = res[sample_cols]

gourp1_c = pd.concat([gourp1_c,pd.DataFrame([[0.030215192,
0.03061371,
0.030124357,
0.030049073,
0.031443815,
0.030857026,
0.038207479]
],columns=gourp1_c.columns)])


norm = False
if norm:
    gourp1_c = gourp1_c.apply(lambda x: x/gourp1_c.max(axis=1)) # 归一化
    gourp1_c.iloc[:-1] = gourp1_c.iloc[:-1]/gourp1_c.iloc[-1]
    # labels = list(unique_ao['Name'])+['Solid Content']
    # lb = 'Triterpene Relative Mass'
    lb = "Relative Content"
else:
    
    lb = 'Content (mg/g, DW)'
labels = list(unique_ao['Name'])
gourp1_c = gourp1_c.iloc[:-1,:].reset_index(drop=True) #不画固含量了
# label作为index,#删掉内标
gourp1_c.index = labels
gourp1_c = gourp1_c[gourp1_c.index!='Chloramphenicol']
# 1是EDGE 6个重复 2 是usp
gourp1 = gourp1_c.iloc[:,:-1]
gourp2 = gourp1_c.iloc[:,-1]


rsd = gourp1.std(axis=1)/gourp1.mean(axis=1)

plt.rcParams['font.sans-serif'] = 'Arial'
sns.set_theme(style="darkgrid")
x = np.arange(gourp1_c.shape[0])
edge_w = 1
error_params=dict(elinewidth=1,ecolor='k',capsize=3)#设置误差标记参数
plt.rc('legend', fontsize=8)
Fig = plt.figure(figsize=(8,8),dpi=300)
plt.bar(x,gourp1.mean(axis=1),0.3,label='EDGE',edgecolor="k",color='r',alpha=.8,
        linewidth=edge_w,yerr=gourp1.std(axis=1),error_kw=error_params)
plt.bar(x+0.3,gourp2,0.3,label='USP',error_kw=error_params,color='b',alpha=.8,
        edgecolor="k",linewidth=edge_w,)
# plt.plot(np.arange(-1,28),[0.6]*29,'--',c='red')
plt.xticks(x,labels=gourp1_c.index,rotation=45,
                fontproperties='Arial',size=8,weight='normal')

plt.ylabel(lb,size=10,fontproperties='Arial',weight='normal')    
plt.yticks(fontproperties='Arial',size=8,weight='normal')
plt.ylim((0,max(plt.yticks()[0])*1.2))
plt.legend(loc='upper right',ncol=2)
plt.tight_layout()
gourp1.to_csv("step01结果/EDGE6.csv")
plt.savefig('step01结果/Norm{}EDGEvsUSP.pdf'.format(norm),dpi=500)
plt.close()
