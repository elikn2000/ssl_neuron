import argparse

import numpy as np
import torch
from ssl_neuron.PV_Space import PVBatchNorm, PVManifold, PVFC, PV_layer_norm, PVFC_2, PVMLR_2, PVManifoldMLR, frechet_mean, PV_to_Poincare
import matplotlib.pyplot as plt
from tqdm import tqdm
import  argparse
parser = argparse.ArgumentParser()
parser.add_argument('--name', help='name of dataset to perform clustering on.', type=str)
parser.add_argument('--metric', help='metric to use for clustering.', type=str)
def get_hyp_var(pts,c):
    mean=frechet_mean(pts,c)[1:]
    return torch.sum(mnfd.dist(torch.from_numpy(pts), torch.from_numpy(mean).unsqueeze(0))**2)/pts.shape[0]
def get_centroid_dist(A, B, metric,c):
        if metric=="Euclidean":
            return np.linalg.norm(np.mean(A, axis=0)-np.mean(B, axis=0))
        else:

            return mnfd.dist(torch.from_numpy(frechet_mean(A,c)[1:]), torch.from_numpy(frechet_mean(B,c)[1:]))

def get_Ward_dist(A,B, metric,c):
    if metric=="Euclidean":
        return np.sqrt(2*(np.sum(np.var(np.concatenate((A,B), axis=0), axis=0))*(len(A)+len(B))-np.sum(np.var(A, axis=0))*len(A)-np.sum(np.var(B, axis=0))*len(B)))
    else:
        
        return np.sqrt(2*(get_hyp_var(np.concatenate((A,B), axis=0), c)*(len(A)+len(B))-get_hyp_var(A,c)*len(A)-get_hyp_var(B,c)*len(B)))
def get_avg_dist(A,B, metric, c):
    
    if metric=="Euclidean":
        total_dist=0
        for p in A:
            for q in B:
                total_dist+=np.linalg.norm(p-q)
        return total_dist/(A.shape[0]*B.shape[0])
    else:
        A=torch.from_numpy(A)
        B=torch.from_numpy(B)
        total_dist=0
        for p in A:
            for q in B:
                total_dist+=mnfd.dist(p,q)
        return total_dist/(A.shape[0]*B.shape[0])
def get_cluster_dist(A,B, metric, method, c):
    if method=="centroid":
        return get_centroid_dist(A,B, metric, c)
    elif method=="ward":
        return get_Ward_dist(A,B, metric, c)
    elif method == "average":
        return get_avg_dist(A,B, metric, c)
    
def merge(clusters, cluster_ids, cluster_dists, metric, method, num_points, c):
    i,j=np.unravel_index(np.argmin(cluster_dists), cluster_dists.shape)
    new_cluster=np.concatenate((clusters[i],clusters[j]), axis=0)
    new_id=2*num_points-len(clusters)
    merge_dist=cluster_dists[i,j]
    clusters.append(new_cluster)
    cluster_ids.append(new_id)
    merged_clusters=(cluster_ids[i], cluster_ids[j])
    clusters.pop(j)
    clusters.pop(i)
    cluster_ids.pop(j)
    cluster_ids.pop(i)
    cluster_dists=np.delete(cluster_dists,[i,j], axis=0)
    cluster_dists=np.delete(cluster_dists,[i,j], axis=1)
   
    new_dists=np.zeros(len(clusters)-1)
    for k in range(len(clusters)-1):
        new_dists[k]=get_cluster_dist(new_cluster, clusters[k], metric, method, c)
    cluster_dists=np.concatenate((cluster_dists, np.expand_dims(new_dists,1)), axis=1)
    cluster_dists=np.concatenate((cluster_dists, np.expand_dims(np.infty*np.ones(len(clusters)), axis=0)), axis=0)
    return clusters, cluster_ids, cluster_dists, merge_dist, merged_clusters

def clustering(points, metric, method, c):
    global mnfd 
    mnfd = PVManifold(k=c)
    clusters=[pt for pt in np.expand_dims(points,1)]
    cluster_dists=np.eye(points.shape[0])*np.infty
    cluster_ids=[i for i in np.arange(0, len(points))]
    for i in tqdm(range(points.shape[0])):
        for j in range(i+1, points.shape[0]):
            cluster_dists[i,j]=get_cluster_dist(clusters[i], clusters[j], metric, method, c)
            
            cluster_dists[j,i]=np.infty

    
    merge_hist=np.empty((0,4))
    
    for k in tqdm(range(points.shape[0]-1)):
        clusters, cluster_ids, cluster_dists, merge_dist, merged_clusters=merge(clusters, cluster_ids, cluster_dists, metric, method, points.shape[0], c)
        merge_hist=np.concatenate((merge_hist,np.array([[merged_clusters[0], merged_clusters[1],merge_dist, len(clusters[-1])]])), axis=0)
        
    return merge_hist
def dendrogram_purity(Z, labels):
    """Exact dendrogram purity from a scipy linkage matrix Z."""
    labels = np.asarray(labels)
    n = len(labels)
    _, y = np.unique(labels, return_inverse=True)
    K = y.max() + 1

    counts = np.zeros((2 * n - 1, K), dtype=np.int64)  # class counts per cluster
    counts[np.arange(n), y] = 1

    total = 0.0
    for i, (a, b, _, size) in enumerate(Z):
        ca, cb = counts[int(a)], counts[int(b)]
        c = ca + cb
        counts[n + i] = c
        total += (ca * cb * c).sum() / size   # new same-class pairs × their purity

    sizes = np.bincount(y)
    n_pairs = (sizes * (sizes - 1) // 2).sum()
    return total / n_pairs

args = parser.parse_args()
name=args.name
labels=[np.repeat(np.arange(0,5),250), np.repeat(np.arange(0,25),50), np.repeat(np.arange(0,125),10)] # super classes, classes, subclasses

embeddings=np.load("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings/"+name+".npy")
merge_hist= clustering(embeddings, args.metric, "ward", c=-1)
purities=[dendrogram_purity(merge_hist, labels[0]), dendrogram_purity(merge_hist, labels[1]), dendrogram_purity(merge_hist, labels[2])]
print("Dendrogram purity for Ward linkage: ", purities)
np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/merge_hists/"+name+"_merge_hist_ward.npy", merge_hist)
merge_hist= clustering(embeddings, args.metric, "average", c=-1)
purities=[dendrogram_purity(merge_hist, labels[0]), dendrogram_purity(merge_hist, labels[1]), dendrogram_purity(merge_hist, labels[2])]
print("Dendrogram purity for Average linkage: ", purities)
np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/merge_hists/"+name+"_merge_hist_average.npy", merge_hist)
merge_hist= clustering(embeddings, args.metric, "centroid", c=-1)
purities=[dendrogram_purity(merge_hist, labels[0]), dendrogram_purity(merge_hist, labels[1]), dendrogram_purity(merge_hist, labels[2])]
print("Dendrogram purity for Centroid linkage: ", purities)
np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/merge_hists/"+name+"_merge_hist_centroid.npy", merge_hist)