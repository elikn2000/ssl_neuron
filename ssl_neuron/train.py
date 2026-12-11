from logging import config
import argparse
import copy
import json
import os
import torch
import wandb
import numpy as np
import torch.optim as optim
from ssl_neuron.utils import AverageMeter, compute_eig_lapl_torch_batch,  neighbors_to_adjacency_torch
from ssl_neuron.classifier import run_cell_type_eval
from ssl_neuron.classifier_synth import run_cell_type_eval_synth


def run_bayesian_sweep(config, count=20, project='SSL_Neuron_Hyperbolic_embedding', entity='ecker-lab'):
    """Create and run a W&B Bayesian sweep for the configured training setup."""
    if not config['validation']['validation_loss']:
        raise ValueError("Bayesian sweeps require validation.validation_loss=True.")
    if count <= 0:
        raise ValueError("Sweep count must be greater than zero.")

    sweep_config = {
        'method': 'bayes',
        'metric': {'name': 'best_val_loss', 'goal': 'minimize'},
        'parameters': {
            'learning_rate': {
                'distribution': 'log_uniform_values',
                'min': 1e-5,
                'max': 1e-3,
            },
            'teacher_temp': {'distribution': 'uniform', 'min': 0.04, 'max': 0.12},
            'move_avg': {'distribution': 'uniform', 'min': 0.99, 'max': 0.9999},
            'contrastive_loss_factor': {
                'distribution': 'uniform',
                'min': 0.0,
                'max': 0.5,
            },
        },
    }

    from ssl_neuron.datasets import build_dataloader
    from ssl_neuron.graphdino import create_model

    wandb.login()
    sweep_id = wandb.sweep(sweep_config, project=project, entity=entity)

    def train_trial():
        with wandb.init(project=project, entity=entity) as run:
            trial_config = copy.deepcopy(config)
            trial_config['optimizer']['lr'] = run.config['learning_rate']
            trial_config['model']['teacher_temp'] = run.config['teacher_temp']
            trial_config['model']['move_avg'] = run.config['move_avg']
            trial_config['model']['contrastive_loss_factor'] = run.config['contrastive_loss_factor']
            trial_config['model']['name'] = '{}_{}'.format(config['model']['name'], run.id)
            run.config.update(trial_config, allow_val_change=True)

            train_loader, val_loader = build_dataloader(trial_config, test=False)
            model = create_model(trial_config)
            Trainer(trial_config, model, [train_loader, val_loader]).train()

    wandb.agent(
        sweep_id,
        function=train_trial,
        count=count,
        project=project,
        entity=entity,
    )
    return sweep_id


class Trainer(object):
    def __init__(self, config, model, dataloaders):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.config = config
        self.model_name = config['model']['name']
        self.ckpt_dir = config['trainer']['ckpt_dir']
        self.save_every = config['trainer']['save_ckpt_every']
        self.classification_every = config['validation']['classification_every']
        self.validation_loss=config['validation']['validation_loss']
        ### datasets
        self.train_loader = dataloaders[0]
        self.val_loader= dataloaders[1]
        ### trainings params
        self.max_iter = config['optimizer']['max_iter']
        self.init_lr = config['optimizer']['lr']
        self.lr_decay_factor=config['optimizer']['lr_scheduler']['factor']
        
        self.exp_decay = config['optimizer']['exp_decay']
        self.lr_warmup = torch.linspace(0., self.init_lr,  steps=(self.max_iter // 50)+1)[1:]
        self.lr_decay = self.max_iter // 5

        self.optimizer = optim.Adam(list(self.model.parameters()), lr=self.init_lr)
        self.use_plateau_lr = config['optimizer']['lr_scheduler_enabled']
        if self.use_plateau_lr:
            plateau_cfg = config.get('optimizer', {}).get('lr_scheduler', {})
            self.lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=plateau_cfg.get('mode', 'min'),
                factor=plateau_cfg.get('factor', 0.5),
                patience=plateau_cfg.get('patience', 5),
                threshold=plateau_cfg.get('threshold', 1e-4),
                cooldown=plateau_cfg.get('cooldown', 0),
                min_lr=plateau_cfg.get('min_lr', 1e-6),
                verbose=plateau_cfg.get('verbose', False),
            )
        else:
            self.lr_scheduler = None
        self.early_stopping_enabled=config['trainer']['early_stopping']['enabled']
        self.max_lr_decays=config['trainer']['early_stopping']['max_lr_decays']
        self.best_val_acc=0
        self.val_acc=0
        self.best_val_loss=float('inf')
      
    def set_lr(self): 
        if self.curr_iter < len(self.lr_warmup):
            lr = self.lr_warmup[self.curr_iter]
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr

        if self.use_plateau_lr:
            return self.optimizer.param_groups[0]['lr']

        lr = self.init_lr * self.exp_decay ** ((self.curr_iter - len(self.lr_warmup)) / self.lr_decay)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        return lr
        

    def train(self):     
        self.curr_iter = 0
        epoch = 0
        self.lr=self.set_lr()

        while self.curr_iter < self.max_iter and (self.lr>self.init_lr*(self.lr_decay_factor**self.max_lr_decays)-1e-6 or self.early_stopping_enabled==False or self.curr_iter<len(self.lr_warmup)):
            # Run one epoch.
            self._train_epoch(epoch)

            if (self.save_every >0 and epoch % self.save_every == 0):
                # Save checkpoint.
                self._save_checkpoint(epoch)
           

            epoch += 1
        
        

    def _train_epoch(self, epoch):
        self.model.train()
        losses = AverageMeter()
        max_val = 0
        teacher_logits= AverageMeter()
        for i, data in enumerate(self.train_loader, 0):
            f1, f2, a1, a2 = [x.to(self.device, dtype=torch.float32, non_blocking=True) for x in data[:4]]
            mask1, mask2 = [x.to(self.device, non_blocking=True) for x in data[4:]]
            n = a1.shape[0]

            # compute positional encoding
            l1 = compute_eig_lapl_torch_batch(a1, self.config['model']['pos_dim'], node_mask=mask1)
            l2 = compute_eig_lapl_torch_batch(a2, self.config['model']['pos_dim'], node_mask=mask2)
            
            self.lr = self.set_lr()
            self.optimizer.zero_grad(set_to_none=True)
            loss, max_val_batch, teacher_logits_avg_avg = self.model(
                f1, f2, a1, a2, l1, l2, 0, mask1, mask2
            )
            max_val= max(max_val, max_val_batch)    

            # optimize 
            loss.sum().backward()
            self.optimizer.step()
            
            # update teacher weights
            self.model.update_moving_average()
    
           
            losses.update(loss.detach(), n)
            teacher_logits.update(teacher_logits_avg_avg.detach(), n)
            self.curr_iter += 1   
        #print('Epoch {} | Loss {:.4f}'.format(epoch, losses.avg))
        epoch_metrics = {
        "loss_train": losses.avg,
        "teacher_logits_avgnorm": torch.norm(teacher_logits.avg, dim=-1).mean().item(),
        "max_norm": max_val,
        "lr": self.lr,
        }
        self.model.eval()
        if self.validation_loss:
            val_losses = AverageMeter()
            with torch.no_grad():
                for data in self.val_loader:
                    f1, f2, a1, a2 = [x.to(self.device, dtype=torch.float32, non_blocking=True) for x in data[:4]]
                    mask1, mask2 = [x.to(self.device, non_blocking=True) for x in data[4:]]
                    n = a1.shape[0]

                    l1 = compute_eig_lapl_torch_batch(a1,self.config['model']['pos_dim'], node_mask=mask1)
                    l2 = compute_eig_lapl_torch_batch(a2,self.config['model']['pos_dim'], node_mask=mask2)

                    loss, _, _ = self.model(
                        f1, f2, a1, a2, l1, l2, 0, mask1, mask2
                    )
                    val_losses.update(loss.detach(), n)
               
            val_loss = val_losses.avg
            if torch.is_tensor(val_loss):
                val_loss = val_loss.mean().item()
            else:
                val_loss = float(val_loss)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                if self.classification_every == 0:
                    self._save_best_model()
            epoch_metrics['loss_val'] = val_loss
            epoch_metrics['best_val_loss'] = self.best_val_loss

        if self.lr_scheduler is not None:
            self.lr_scheduler.step(val_losses.avg)
        epoch_metrics['lr'] = self.optimizer.param_groups[0]['lr']
        wandb.log(epoch_metrics, step=epoch)

        if (self.classification_every > 0 and epoch % self.classification_every == 0):
            if self.config['data']['path']== "/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/":
                try:
                    self.val_acc=run_cell_type_eval(self.model, self.train_loader.dataset, self.val_loader.dataset, self.model_name, self.device,  method=self.config['testing']['Classifier'], num_hidden=self.config['testing']['num_hidden'], dim_hidden=self.config['testing']['dim_hidden'], embedding=self.config['testing']['embedding'], save_embedding_label=False, to_wandb=True, save_model=False, save_confusion_matrix=False, loc_embedding=0, k=self.config['model']['curvature'])
                except Exception:
                    pass
            else:
                graph_types=np.load(self.config['data']['path']+'/graph_types_by_id.npy')
                try:
                    self.val_acc=run_cell_type_eval_synth(self.model, self.config, self.train_loader.dataset, self.val_loader.dataset, graph_types, self.device,   loc_embedding=0, k=self.config['model']['curvature'], class_level=1)
                except Exception:
                    pass
        # elif self.curr_iter >= self.max_iter and self.config['testing']['final_testing']:
        #     val_acc=run_cell_type_eval(self.model, self.train_loader.dataset, self.val_loader.dataset, self.model_name, self.device,  method=self.config['testing']['Classifier'], num_hidden=self.config['testing']['num_hidden'], dim_hidden=self.config['testing']['dim_hidden'], embedding=self.config['testing']['embedding'], save_embedding_label=self.config['testing']['save_embedding_label'], to_wandb=self.config['testing']['to_wandb'], save_model=self.config['testing']['save_model'], save_confusion_matrix=self.config['testing']['save_confusion_matrix'], loc_embedding=0, k=self.config['model']['curvature'])
            
            if self.val_acc > self.best_val_acc:

            # Improvement
                self.best_val_acc = self.val_acc

            # Save complete training state
            
                self._save_best_model()

        self.model.train()

    def _save_checkpoint(self, epoch):
        filename = '{}_{}.pt'.format(self.model_name, epoch)
        PATH = os.path.join(self.ckpt_dir, filename)
        torch.save(self.model.state_dict(), PATH)
        print('Save model after epoch {} as {}.'.format(epoch, filename))
    def _save_best_model(self):
        filename = '{}_best.pt'.format(self.model_name)
        PATH= os.path.join(self.ckpt_dir, filename)
        torch.save(self.model.state_dict(),PATH)
        print('Save new best model as {}.'.format(filename))


def main():
    parser = argparse.ArgumentParser(description='Run a W&B Bayesian training sweep.')
    parser.add_argument(
        '--config',
        default='./ssl_neuron/configs/config.json',
        help='Path to the training JSON configuration.',
    )
    parser.add_argument(
        '--count',
        type=int,
        default=20,
        help='Number of sweep trials to run.',
    )
    parser.add_argument('--project', default='SSL_Neuron_Hyperbolic_embedding')
    parser.add_argument('--entity', default='ecker-lab')
    args = parser.parse_args()

    with open(args.config) as config_file:
        config = json.load(config_file)
    run_bayesian_sweep(
        config,
        count=args.count,
        project=args.project,
        entity=args.entity,
    )


if __name__ == '__main__':
    main()