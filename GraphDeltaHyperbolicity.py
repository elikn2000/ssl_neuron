import numpy as np
import networkx as nx
import ot
from scipy.spatial.distance import cdist
import json

import torch
import torch.nn as nn
import pandas as pd
from ssl_neuron.datasets import GraphDataset, build_dataloader
from ssl_neuron.graphdino import create_model
from tqdm import tqdm
from ssl_neuron.PV_Space import PVBatchNorm, PVManifold, PVFC, PV_layer_norm, PVFC_2, PVMLR_2, PVManifoldMLR
from ssl_neuron.utils import neighbors_to_adjacency_torch, compute_eig_lapl_torch_batch, plot_neuron
from ssl_neuron.Analysis_utils import Delta_Hyperbolicity
from scipy.stats import gaussian_kde









def graph_shortest_path_distances(A):
    """
    A: binäre Adjazenzmatrix, 1 = Kante, 0 = keine Kante.
       Diagonale darf 1 sein.

    Returns:
        C: kürzeste-Pfad-Distanzmatrix
    """

    A = A.copy().astype(float)

    # Diagonale entfernen
    np.fill_diagonal(A, 0)

    G = nx.from_numpy_array(A)

    # Kürzeste Pfadlängen
    C = nx.floyd_warshall_numpy(G)

    C = np.asarray(C, dtype=float)

    return C


def geometric_graph_distance_matrix(positions, adjacency):
    """
    Berechnet die geometrische Kürzestweg-Distanzmatrix eines Graphen.

    Parameters
    ----------
    positions : np.ndarray, shape (N, d)
        Euklidische Positionen der Nodes.
    adjacency : np.ndarray, shape (N, N)
        Binäre Adjazenzmatrix.
        1 = Kante, 0 = keine Kante.
        Die Diagonale wird ignoriert.

    Returns
    -------
    C : np.ndarray, shape (N, N)
        Geometrische Kürzestweg-Distanzen.
    """

    positions = np.asarray(positions, dtype=float)
    adjacency = np.asarray(adjacency)

    n = len(positions)

    # Graph erzeugen
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Kanten hinzufügen
    for i in range(n):
        for j in range(i + 1, n):

            if adjacency[i, j] != 0:

                # Euklidische Länge der Kante
                edge_length = np.linalg.norm(
                    positions[i] - positions[j]
                )

                G.add_edge(
                    i,
                    j,
                    weight=edge_length
                )

    # Kürzeste geometrische Wege
    C = nx.floyd_warshall_numpy(
        G,
        weight="weight"
    )

    return np.asarray(C, dtype=float)


def gromov_wasserstein_distance(
    positions1,
    adjacency1,
    positions2,
    adjacency2,
):
    """
    Berechnet die Gromov-Wasserstein-Distanz
    zwischen zwei geometrisch eingebetteten Graphen.

    Die Graphdistanz zwischen zwei Nodes ist die Länge
    des geometrisch kürzesten Weges entlang der Graphkanten.

    Returns
    -------
    distance : float
        Gromov-Wasserstein-Distanz.

    transport : np.ndarray
        Optimale Transport-/Matching-Matrix.
    """

    # Geometrische Graphmetriken
    C1 = geometric_graph_distance_matrix(
        positions1,
        adjacency1
    )

    C2 = geometric_graph_distance_matrix(
        positions2,
        adjacency2
    )

    # Gleichverteilung auf den Nodes
    p = np.ones(len(positions1)) / len(positions1)
    q = np.ones(len(positions2)) / len(positions2)

    # GW-Transportplan
    transport = ot.gromov.gromov_wasserstein(
        C1,
        C2,
        p,
        q,
        loss_fun="square_loss"
    )

    # GW objective / loss
    loss = ot.gromov.gromov_wasserstein2(
        C1,
        C2,
        p,
        q,
        loss_fun="square_loss"
    )

    distance = np.sqrt(loss)

    return distance
def fused_gw(
    positions1,
    adjacency1,
    positions2,
    adjacency2,
    alpha=0.5,
):
    """
    positions1: (N, d)
    adjacency1: (N, N)
    positions2: (M, d)
    adjacency2: (M, M)

    alpha:
        0 -> nur Positionen
        1 -> nur Graphstruktur

    Returns:
        distance
        transport_plan
    """

    # --------------------------------------------------
    # 1. Graph-Distanzen
    # --------------------------------------------------

    C1 = graph_shortest_path_distances(adjacency1)
    C2 = graph_shortest_path_distances(adjacency2)

    # --------------------------------------------------
    # 2. Euklidische Distanz zwischen Nodes
    # --------------------------------------------------

    M = cdist(positions1, positions2, metric="euclidean") ** 2

    # --------------------------------------------------
    # 3. Node-Gewichte
    # --------------------------------------------------
    C1 /= C1.max()
    C2 /= C2.max()
    M  /= M.max()
    n = len(positions1)
    m = len(positions2)

    p = np.ones(n) / n
    q = np.ones(m) / m

    # --------------------------------------------------
    # 4. Fused Gromov-Wasserstein
    # --------------------------------------------------

    T = ot.gromov.fused_gromov_wasserstein(
        M,
        C1,
        C2,
        p,
        q,
        loss_fun="square_loss",
        alpha=alpha,
    )

    # Kosten berechnen
    loss = ot.gromov.fused_gromov_wasserstein2(
        M,
        C1,
        C2,
        p,
        q,
        loss_fun="square_loss",
        alpha=alpha,
    )

    return loss
def delta_hyp(dismat):
    
        p = 0
        row = dismat[p, :][np.newaxis, :]
        col = dismat[:, p][:, np.newaxis]
        XY_p = 0.5 * (row + col - dismat)

        maxmin = np.max(np.minimum(XY_p[:, :, None], XY_p[None, :, :]), axis=1)
        return np.max(maxmin - XY_p)
config = json.load(open("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/configs/config.json"))
dset=GraphDataset(config, mode='test', max_samples=10, normalize=True)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num=dset.__len__()

dists=np.zeros((num,num))
for i in range(num-1):
    for j in range(i+1,num):
        feat1, neigh1 = dset.__getsingleitem__(i)
        adj1 = neighbors_to_adjacency_torch(neigh1, list(neigh1.keys())).float().cpu()[None, ][0].numpy()
        feat2, neigh2 = dset.__getsingleitem__(j)
        adj2 = neighbors_to_adjacency_torch(neigh2, list(neigh2.keys())).float().cpu()[None, ][0].numpy()
        dists[i,j]=gromov_wasserstein_distance(feat1,adj1,feat2,adj2)
        dists[j,i]=dists[i,j]
print(f"delta-hyperbolicity: "+str(delta_hyp(dists)))

# result: delta-hyperbolicity: 0.048175020256191595