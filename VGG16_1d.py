from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
import random
import numpy as np
import seaborn as sns
from sklearn.metrics import (confusion_matrix,accuracy_score,
                             silhouette_score,davies_bouldin_score,
                             calinski_harabasz_score)

BATCH_SIZE = 10
EPOCH = 100
N_CLASSES = 5
LR = 0.001
seed = 234

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
     
setup_seed(seed)

class VGG16(nn.Module):
    def __init__(self, num_classes=1000):
        super(VGG16, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),  # 输入通道为1，输出通道为64
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool1d(7)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x



class MyDataset(Dataset):
    def __init__(self,specs,labels):
        self.specs = specs
        self.labels = labels

    def __getitem__(self, index):
        spec,target = self.specs[index],self.labels[index]
        return spec,target

    def __len__(self):
        return len(self.specs)

# In[] load data
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate,KFold
from sklearn.metrics import (confusion_matrix,accuracy_score,
                             silhouette_score,davies_bouldin_score,
                             calinski_harabasz_score)



sample_table = pd.read_excel(r'70批样信息表.xlsx')
fnames = sample_table['File Name']
class1 = sample_table['class1']
class2 = sample_table['class2']
ticpath = r'G:\WatersData\LZ0415.PRO\TIC'

img1s = []
img2s = []
tics = []
imgs = []
for n in fnames:
    tic = pd.read_table(os.path.join(ticpath,n+".txt"),names=['RT','Value'])
    tic.index = tic['RT']
    tic = tic.drop(columns=['RT'])
    tics.append(tic)
_tics = [t.values[:3000] for t in tics] # 强制对齐
_tics = np.hstack(_tics).T
_tics = _tics[2:]
class2 = class2[2:] # 去除空白

# In[]

import torch.optim as optim




def train(model, TrainLoader, criterion, optimizer,device):

    model.train()
    running_loss = 0.0

    for inputs, labels in TrainLoader:
        inputs = inputs.to(torch.float32)
        labels = labels.to(torch.long)
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(TrainLoader)

def test(model, test_loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(torch.float32)
            labels = labels.to(torch.long)
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return test_loss / len(test_loader), accuracy, predicted

# 创建一维VGG16模型

# 定义模型、数据加载器、损失函数、优化器等
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 训练循环
kf = KFold(n_splits=5)
y = class2.map({b:a for a,b in enumerate(set(class2))}).values
accs = np.zeros(5)
all_labels = []
all_preds = []
for k, (train_idx,test_idx) in enumerate(kf.split(_tics)):
    model = VGG16(num_classes=5)  # 输出类别数
    criterion = nn.CrossEntropyLoss().to(device)  # 损失函数为焦损函数，多用于类别不平衡的多分类问题
    optimizer = optim.Adam(model.parameters(), lr=LR)
    X_train = _tics[train_idx]
    X_test = _tics[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    X_train_new = X_train[:, np.newaxis, :]  #
    X_test_new = X_test[:,np.newaxis,:]
    traindata = MyDataset(X_train_new, y_train)
    testdata = MyDataset(X_test_new, y_test)
    TrainLoader = DataLoader(traindata,batch_size=BATCH_SIZE)
    TestLoader = DataLoader(testdata,batch_size=1000)
    for epoch in range(EPOCH):
        train_loss = train(model, TrainLoader, criterion, optimizer, device)
        print(f'Epoch {epoch + 1}/{EPOCH}, Training Loss: {train_loss:.4f}')
        # 评估模型
    test_loss, test_accuracy,y_pred = test(model, TestLoader, criterion, device)
    accs[k] = test_accuracy
    all_labels.append(y_test)
    all_preds.append(y_pred)
    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')
print("Average accuracy {:>4f}%".format(accs.mean()))

all_preds = torch.cat(all_preds,dim=0)
all_labels = np.hstack(all_labels)
res = {"pred":all_preds,
       "labels":all_labels,
       "acc":accs}


cfm = confusion_matrix( all_labels, all_preds)
plt.figure(dpi=200)
sns.heatmap(cfm, cmap='Blues',annot=True,
            xticklabels=set(all_labels),
            yticklabels=set(all_labels),)
# plt.xlabel('Predicted label')
plt.xlabel("Predicted label")
plt.ylabel('True label')


import pickle
with open('1d_vgg16_res.pkl', 'wb') as file:
    # 使用pickle.dump将数据保存到文件
    pickle.dump(res, file)
    
with open("1d_vgg16_res.pkl",'rb') as file:
    res = pickle.load(file)
    
# with open("MS1_2d_vgg16_res.pkl",'rb') as file:
#     res = pickle.load(file)