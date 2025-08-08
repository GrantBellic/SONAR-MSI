"""
读取保存的结果
"""

from sklearn.metrics import (confusion_matrix,f1_score,precision_score,accuracy_score,
                             matthews_corrcoef,recall_score)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pickle
import pandas as pd

sns.set_theme(rc={"figure.dpi": 150,
                  "font.family":"Arial",
                  "xtick.labelsize":14,
                  "ytick.labelsize":14,
                  'legend.fontsize': 5})

classmap = {'GL':0,'GA':1,'GW':2,'GO':3,'GS':4}


with open("改label结果/1d_vgg16_res.pkl",'rb') as file:
    res = pickle.load(file)
    acc = sum(res['pred'].numpy() == res['labels'])/len(res['pred'])
    print('PEAK acc: ', acc)
    
    all_labels = res['labels']
    all_preds = res['pred']
    cfm = confusion_matrix( all_labels, all_preds)
    prc = precision_score(all_labels,all_preds,average='weighted')
    f1 = f1_score(all_labels,all_preds,average='weighted')
    acc = accuracy_score(all_labels, all_preds)
    rec = recall_score(all_labels,all_preds,average='weighted')
    mcc = matthews_corrcoef(all_labels, all_preds)
    plt.figure(dpi=200,figsize=(6,6))
    sns.heatmap(cfm, cmap='Blues',annot=True,
                annot_kws={"size":20},
                xticklabels=list(classmap.keys()),
                yticklabels=list(classmap.keys()),)
    # plt.xlabel('Predicted label')
    plt.xlabel("Predicted label",fontdict={"size":20})
    plt.ylabel('True label',fontdict={"size":20})
    # plt.title('ACC: {:.2f}% RC : {:.2f} F1 :{:.2f} MCC :{:.2f}'.format(acc*100,rec*100,f1*100,mcc*100),fontdict={"size":20})
    plt.tight_layout()
    plt.savefig("改label结果/1d_vgg16_cfm",dpi=300)
    plt.close()
    
res1 = pd.Series([prc,rec,acc,f1,mcc],
                 index=['precision','sensitivity','accuracy','f1_score','mcc'],
                 name='Peak')  
    
with open("改label结果/MS224_2d_vgg16_res.pkl",'rb') as file:
    res = pickle.load(file)
    acc = sum(res['pred']==res['labels'])/len(res['pred'])
    print('MS1 acc: ', acc)

    all_labels = res['labels'].tolist()
    all_preds = res['pred'].tolist()
    cfm = confusion_matrix( all_labels, all_preds)
    plt.figure(dpi=200,figsize=(6,6))
    f1 = f1_score(all_labels,all_preds,average='weighted')
    prc = precision_score(all_labels,all_preds,average='weighted')
    acc = accuracy_score(all_labels, all_preds)
    rec = recall_score(all_labels,all_preds,average='weighted')
    mcc = matthews_corrcoef(all_labels, all_preds)
    sns.heatmap(cfm, cmap='Blues',annot=True,
                annot_kws={"size":20},
                xticklabels=list(classmap.keys()),
                yticklabels=list(classmap.keys()),)
    # plt.xlabel('Predicted label')
    plt.xlabel("Predicted label",fontdict={"size":20})
    plt.ylabel('True label',fontdict={"size":20})
    # plt.title('ACC: {:.2f}% RC : {:.2f} F1 :{:.2f} MCC :{:.2f}'.format(acc*100,rec*100,f1*100,mcc*100),fontdict={"size":20})
    plt.tight_layout()
    plt.savefig("改label结果/MS224_cfm",dpi=300)

res2 = pd.Series([prc,rec,acc,f1,mcc],
                 index=['precision','sensitivity','accuracy','f1_score','mcc'],
                 name='MSI')
res = pd.concat([res1,res2],axis=1)
res.to_csv("改label结果/results.csv")  
