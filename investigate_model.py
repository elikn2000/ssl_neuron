import json
import torch
from tqdm import tqdm
import seaborn as sns
from sklearn.manifold import TSNE
import numpy as np
import argparse
from ssl_neuron.datasets import GraphDataset
from ssl_neuron.utils import plot_neuron, plot_tsne, neighbors_to_adjacency_torch, compute_eig_lapl_torch_batch
from ssl_neuron.graphdino import create_model
from ssl_neuron.datasets import build_dataloader
from ssl_neuron.classifier import run_cell_type_eval
from ssl_neuron.classifier_synth import run_cell_type_eval_synth
from ssl_neuron.PV_Space import PV_to_Poincare
import wandb

parser = argparse.ArgumentParser()
parser.add_argument('--config', help='Path to config file.', type=str, default='./ssl_neuron/configs/config.json')


def get_latents(model, config, indices=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    # for i in indices:
    #     graphs.append([np.load("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/synthetical_graphs/skeletons/"+str(i)+"/features.npy")[:,:3],np.load("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/synthetical_graphs/skeletons/"+str(i)+"/neighbors.pkl", allow_pickle=True)])
    dset=GraphDataset(config,mode='all', normalize=True )
    latents = np.zeros((dset.__len__(), config['model']['emb_dim']))
    if indices is None:
        indices=range(dset.__len__())
    for i in indices:
        feat, neigh= dset.__getsingleitem__(i)
        adj = neighbors_to_adjacency_torch(neigh, list(neigh.keys())).float().to(device)[None, ]
        lapl = compute_eig_lapl_torch_batch(adj, pos_enc_dim=config['model']['pos_dim']).float().to(device)
        feat = torch.from_numpy(feat).float().to(device)[None, ]
        latents[i] = (model.student_encoder.forward(feat, adj, lapl,0)[0].cpu().detach()).numpy()
            
    
    np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings/{}.npy".format(config["model"]["name"]), latents)
def classify(model, config, loc_embedding):
    if config['testing']['to_wandb']:
        wandb.login()
        wandb.init(project='SSL_Neuron_Hyperbolic_embedding', entity="ecker-lab", config=config, name="Class_{}_{}".format(config['testing']['Classifier'], config['model']['name']))
    train_dataset = GraphDataset(config, mode='train', normalize=config['data']['normalize'])
    val_dataset = GraphDataset(config, mode='val', normalize=config['data']['normalize'])
    run_cell_type_eval(model, train_dataset, val_dataset, name=config['model']['name'], device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), loc_embedding=loc_embedding, method=config['testing']['Classifier'], num_hidden=config['testing']['num_hidden'], dim_hidden=config['testing']['dim_hidden'], embedding=config['testing']['embedding'], save_embedding_label=config['testing']['save_embedding_label'], to_wandb=config['testing']['to_wandb'], save_model=config['testing']['save_model'], save_confusion_matrix=config['testing']['save_confusion_matrix'] )
def classify_synth(model, config, class_level):
    if config['testing']['to_wandb']:
        wandb.login()
        wandb.init(project='SSL_Neuron_Hyperbolic_embedding', entity="ecker-lab", config=config, name="Class_{}_{}".format(config['testing']['Classifier'], config['model']['name']))
    train_dataset = GraphDataset(config, mode='train', normalize=config['data']['normalize'])
    val_dataset = GraphDataset(config, mode='val', normalize=config['data']['normalize'])
    graph_types=np.load(config['data']['path']+'/graph_types_by_id.npy')
    run_cell_type_eval_synth(model, config, train_dataset, val_dataset, graph_types, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), loc_embedding=0, class_level=class_level)
args = parser.parse_args()

config = json.load(open(args.config))
model=create_model(config)
state_dict = torch.load('ssl_neuron/ckpts/{}_{}.pt'.format(config['model']['name'], str(config['testing']['epoch'])), map_location=torch.device('cpu'))

model.load_state_dict(state_dict, strict=True)

if torch.cuda.is_available():
    model.cuda()
classify_synth(model, config,0)
classify_synth(model, config,1)
classify_synth(model, config,2)
get_latents(model, config)