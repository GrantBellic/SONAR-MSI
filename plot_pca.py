import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

"""
参考https://blog.csdn.net/ThePaK/article/details/129323910，作者有解释椭圆
"""

def plot_point_cov(points, nstd=2, ax=None, **kwargs):
    # 求所有点的均值作为置信圆的圆心
    pos = points.mean(axis=0)
    # 求协方差
    cov = np.cov(points, rowvar=False)
 
    return plot_cov_ellipse(cov, pos, nstd, ax, **kwargs)
 
def plot_cov_ellipse(cov, pos, nstd=2, ax=None, **kwargs):
    def eigsorted(cov):
        cov = np.array(cov)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        return vals[order], vecs[:, order]
    if ax is None:
        ax = plt.gca()
    vals, vecs = eigsorted(cov)
 
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * nstd * np.sqrt(vals)
    ellip = Ellipse(xy=pos, width=width, height=height, angle=theta, **kwargs)
    ax.add_artist(ellip)
    return ellip
 
'''画置信圆'''
def show_ellipse(X, labels, flag=1):
    # 定义颜色
    # classmap = {"GL":0,"GA":1,"GW":2,"GO":3,"GS":4}
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    colors = ['tab:blue', 'tab:orange','tab:green','tab:red',
              'tab:purple','tab:brown','tab:pink','tab:gray','tab:olive','tab:cyan']
    # regions = list(set(labels))
    regions = ["GW","GA","GS","GL","GO"] # 专为灵芝定好颜色
    # 定义分辨率
    plt.figure(figsize=(8,8),dpi=150)
    # 三分类则为3
    for i in range(0, len(regions)):
        pts = X_pca[labels == regions[i], :]
        new_x, new_y = X_pca[labels==regions[i], 0], X_pca[labels==regions[i], 1]
        
        plt.plot(new_x, new_y, '.', color=colors[i], label=regions[i], markersize=24,alpha=.6)
 
        plot_point_cov(pts, nstd=3, alpha=0.25, color=colors[i])
 
    # 添加坐标轴
    plt.xlim(min(X_pca[:,0])*1.5, max(X_pca[:,0])*1.5)
    plt.ylim(min(X_pca[:,1])*1.5, max(X_pca[:,1])*1.5)
    plt.xticks(size=16, family='Arial')
    plt.yticks(size=16, family='Arial')
    font = {'family': 'Arial', 'size': 18}
    plt.xlabel('PC1 ({}%)'.format(round(pca.explained_variance_ratio_[0] * 100, 2)),font)
    plt.ylabel('PC2 ({}%)'.format(round(pca.explained_variance_ratio_[1] * 100, 2)),font)
 
    plt.legend( loc='upper right')
    plt.show()
