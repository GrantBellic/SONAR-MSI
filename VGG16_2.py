import torch
import torch.nn as tnn
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from sklearn.model_selection import KFold
import numpy as np
import matplotlib.pyplot as plt
import random
from sklearn.metrics import (confusion_matrix,accuracy_score,
                             silhouette_score,davies_bouldin_score,
                             calinski_harabasz_score)
import seaborn as sns

BATCH_SIZE = 12
LEARNING_RATE = 0.001
EPOCH = 100
N_CLASSES = 5
seed = 1234
M = 'MS12'

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(seed)     
     
transform = transforms.Compose([
    transforms.RandomResizedCrop(1024),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean = [ 0.485, 0.456, 0.406 ],
                         std  = [ 0.229, 0.224, 0.225 ]),
    ])

# trainData = dsets.ImageFolder('./imgdata/train', transform)
# testData = dsets.ImageFolder('./imgdata/test', transform)

# trainLoader = torch.utils.data.DataLoader(dataset=trainData, batch_size=BATCH_SIZE, shuffle=True)
# testLoader = torch.utils.data.DataLoader(dataset=testData, batch_size=BATCH_SIZE, shuffle=False)
datasets = dsets.ImageFolder(f'./imgdata/{M}', transform)

def conv_layer(chann_in, chann_out, k_size, p_size):
    layer = tnn.Sequential(
        tnn.Conv2d(chann_in, chann_out, kernel_size=k_size, padding=p_size),
        tnn.BatchNorm2d(chann_out),
        tnn.ReLU()
    )
    return layer

def vgg_conv_block(in_list, out_list, k_list, p_list, pooling_k, pooling_s):

    layers = [ conv_layer(in_list[i], out_list[i], k_list[i], p_list[i]) for i in range(len(in_list)) ]
    layers += [ tnn.MaxPool2d(kernel_size = pooling_k, stride = pooling_s)]
    return tnn.Sequential(*layers)

def vgg_fc_layer(size_in, size_out):
    layer = tnn.Sequential(
        tnn.Linear(size_in, size_out),
        tnn.BatchNorm1d(size_out),
        tnn.ReLU()
    )
    return layer

class VGG16(tnn.Module):
    def __init__(self, n_classes=1000):
        super(VGG16, self).__init__()

        # Conv blocks (BatchNorm + ReLU activation added in each block)
        self.layer1 = vgg_conv_block([3,64], [64,64], [3,3], [1,1], 2, 2)
        self.layer2 = vgg_conv_block([64,128], [128,128], [3,3], [1,1], 2, 2)
        self.layer3 = vgg_conv_block([128,256,256], [256,256,256], [3,3,3], [1,1,1], 2, 2)
        self.layer4 = vgg_conv_block([256,512,512], [512,512,512], [3,3,3], [1,1,1], 2, 2)
        self.layer5 = vgg_conv_block([512,512,512], [512,512,512], [3,3,3], [1,1,1], 2, 2)
        self.layer6 = vgg_conv_block([512,256,256], [256,256,256], [3,3,3], [1,1,1], 2, 2)
        self.layer7 = vgg_conv_block([256,128,128], [128,128,128], [3,3,3], [1,1,1], 2, 2)

        # FC layers
        self.layer8 = vgg_fc_layer(8*8*128, 4096)
        self.layer9 = vgg_fc_layer(4096, 4096)

        # Final layer
        self.layer10 = tnn.Linear(4096, n_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        vgg16_features = self.layer7(out)
        out = vgg16_features.view(out.size(0), -1)
        out = self.layer8(out)
        out = self.layer9(out)
        out = self.layer10(out)

        return vgg16_features, out

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")      
vgg16 = VGG16(n_classes=N_CLASSES).to(device)
# vgg16.cuda()

# Loss, Optimizer & Scheduler
cost = tnn.CrossEntropyLoss()
optimizer = torch.optim.Adam(vgg16.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

# Train the model

kf = KFold(n_splits=5)
total_pred = []
total_label = []

for k,(train_idx,test_idx) in enumerate(kf.split(datasets)):

    train_fold = torch.utils.data.dataset.Subset(datasets, train_idx)
    test_fold = torch.utils.data.dataset.Subset(datasets, test_idx)    
 
    # 打包成DataLoader类型 用于 训练
    trainLoader = torch.utils.data.DataLoader(dataset=train_fold, batch_size=BATCH_SIZE, shuffle=True)
    testLoader = torch.utils.data.DataLoader(dataset=test_fold, batch_size=1000, shuffle=True)

    for epoch in range(EPOCH):
    
        avg_loss = 0
        cnt = 0
        for images, labels in trainLoader:
            images = images.to(device)
            labels = labels.to(device)
    
            # Forward + Backward + Optimize
            optimizer.zero_grad()
            _, outputs = vgg16(images)
            loss = cost(outputs, labels)
            avg_loss += loss.data
            cnt += 1
            print("[E: %d] loss: %f, avg_loss: %f" % (epoch, loss.data, avg_loss/cnt))
            loss.backward()
            optimizer.step()
        scheduler.step(avg_loss)

    # Test the model
    vgg16.eval()
    correct = 0
    total = 0
    
    for images, labels in testLoader:
        images = images.to(device)
        _, outputs = vgg16(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted.cpu() == labels).sum()
        print(predicted, labels, correct, total)
        total_pred.append(predicted)
        total_label.append(labels)
    print("fold {} avg acc: {:.4f}%".format(k,100* correct/total))

total_pred = torch.cat(total_pred,dim=0)
total_label = torch.cat(total_label,dim=0)
acc = sum(total_pred.cpu()==total_label.cpu())/len(total_pred)

print("average accuray of {} folds: {:.2f}%".format(k,100*acc))

res = {"pred":total_pred,
       "labels":total_label,
       "acc":acc}

# 保存结果
cfm = confusion_matrix( total_label.cpu(),total_pred.cpu(),)
plt.figure(dpi=200)
sns.heatmap(cfm, cmap='Blues',annot=True,
            xticklabels=set(total_label.tolist()),
            yticklabels=set(total_label.tolist()),)
# plt.xlabel('Predicted label')
plt.xlabel("Predicted label")
plt.ylabel('True label')
plt.savefig(f"{M}_cfm")
plt.close()


import pickle
with open(f'{M}_2d_vgg16_res.pkl', 'wb') as file:
    # 使用pickle.dump将数据保存到文件
    pickle.dump(res, file)
    
with open(f"{M}_2d_vgg16_res.pkl",'rb') as file:
    res = pickle.load(file)