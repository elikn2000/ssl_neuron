import torch
import numpy as np
import wandb
from sklearn.linear_model import RidgeClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from ssl_neuron.PV_Space import PVManifoldMLR, PV_MLP_Classifier
from ssl_neuron.utils import compute_eig_lapl_torch_batch
from ssl_neuron.datasets import variable_length_collate
import pandas as pd
import pickle
import logging 

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

def run_cell_type_eval_synth(model, config, train_dataset, val_dataset, graph_types, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),  loc_embedding=0, k=-1, name_appendix=None, class_level=0):
    """Evaluate cell-type classification from model embeddings.

    Reuses already-loaded datasets (just switches them to inference mode temporarily)
    to avoid the slow dataset reload. Results are logged to wandb.
    """
    logging.info("Running cell-type classification eval...")
    name=config['model']['name']
    method=config['testing']['Classifier'] 
    num_hidden=config['testing']['num_hidden'] 
    dim_hidden=config['testing']['dim_hidden']
    embedding=config['testing']['embedding']
    save_embedding_label=config['testing']['save_embedding_label']
    to_wandb=config['testing']['to_wandb']
    save_model=config['testing']['save_model']
    save_confusion_matrix=config['testing']['save_confusion_matrix'] 
    pos_enc_dim=config['model']['pos_dim']
    # Switch datasets to inference mode (no augmentation, no branch dropping)
    orig_states = []
    for ds in [train_dataset, val_dataset]:
        orig_states.append((ds.inference, ds.n_drop_branch, ds.jitter_var,
                            ds.translate_var, ds.rotation_axis))
        ds.inference = True
        ds.n_drop_branch = 0
        ds.jitter_var = 0
        ds.translate_var = 0
        ds.rotation_axis = None

    # Extract embeddings, tracking which split each neuron came from
    # num_workers=0: avoid spawning worker processes after training (OOM risk)
    all_embeddings, all_cell_ids, all_splits = [], [], []
    train_embeddings, val_embeddings=[],[]
    model.eval()
    with torch.no_grad():
        for split_name, ds in [("train", train_dataset), ("val", val_dataset)]:
            loader = DataLoader(ds, batch_size=128, shuffle=False, drop_last=False,
                                num_workers=0, 
                                pin_memory=False, collate_fn=variable_length_collate)
            for batched_g in loader:
                f1, _, a1, _, mask1, _ = batched_g
                f1 = f1.to(device, dtype=torch.float32, non_blocking=True)
                a1 = a1.to(device, dtype=torch.float32, non_blocking=True)
                mask1 = mask1.to(device, non_blocking=True)
               
                # compute positional encoding
                l1 = compute_eig_lapl_torch_batch(a1, pos_enc_dim=pos_enc_dim, node_mask=mask1)
                vector_embedding, projection = model.student_encoder(
                    f1, a1, l1, loc_embedding, node_mask=mask1
                )
                # embedding has shape (batch_size, embedding_dim); extend list with
                # per-sample embeddings so lengths match `0ds.cell_ids` later.
                if embedding == "vector_embedding":
                    if split_name == "train":
                        train_embeddings.extend(vector_embedding.cpu().numpy())
 
                    elif split_name == "val":
                        val_embeddings.extend(vector_embedding.cpu().numpy())

                elif embedding == "projection": 
                    if split_name == "train":
                        train_embeddings.extend(projection.cpu().numpy())
                    elif split_name == "val":
                        val_embeddings.extend(projection.cpu().numpy())
                   
            if split_name=="train":
                train_ids=np.array(ds.cell_ids)
            elif split_name=="val":
                val_ids=np.array(ds.cell_ids)
    # Restore dataset state
    for ds, state in zip([train_dataset, val_dataset], orig_states):
        ds.inference, ds.n_drop_branch, ds.jitter_var, ds.translate_var, ds.rotation_axis = state

  
    
    if class_level==0:
        graph_types=graph_types//25
        total_types = np.arange(0,5,1)
    elif class_level ==1:
        graph_types= graph_types//5
        total_types = np.arange(0,25,1)
    else:
        total_types = np.arange(0,125,1)

    x_train = np.array(train_embeddings)
    y_train = graph_types[train_ids]
    non_valid=np.where(y_train==-1)
    y_train=np.delete(y_train, non_valid)
    x_train=np.delete(x_train, non_valid, axis=0)
    x_test = np.array(val_embeddings)
    y_test = graph_types[val_ids]
    non_valid=np.where(y_test==-1)
    y_test=np.delete(y_test, non_valid)
    x_test=np.delete(x_test, non_valid, axis=0)
    

    
    num_total_types=len(total_types)
    embedding_dim=x_train.shape[1]
    
    if method == "MLP":
        # multi_class='multinomial' uses the cross-entropy loss (softmax)
        # solver='lbfgs' is the default and supports multinomial regression
        MLP = MLP_Classifier(num_hidden=num_hidden, dim_hidden=dim_hidden, classes=total_types, in_features=embedding_dim)

        # Training
        MLP.train_MLP_Classifier(X=x_train,y=y_train, epochs=100, lr=0.01, batch_size=128, device=device)

        # Predictions
        MLP_acc = accuracy_score(y_test, MLP.predict(x_test))
        MLP_bal = balanced_accuracy_score(y_test, MLP.predict(x_test))
        logging.info(f"MLPCV      | acc={MLP_acc:.4f}  bal_acc={MLP_bal:.4f}")
        logging.info(f"GraphDINO ref| acc=0.4411  bal_acc=0.3413")
        # Overfitting check: fit Ridge on gmae-train neurons, test on gmae-val neurons
        df_tr = df[df["gmae_split"] == "train"].reset_index(drop=True)
        df_vl = df[df["gmae_split"] == "val"].reset_index(drop=True)
        if len(df_tr) > 10 and len(df_vl) > 10:
            X_tr = np.stack(df_tr["emb"].values)
            y_tr = df_tr["cell_type"].values
            X_vl = np.stack(df_vl["emb"].values)
            y_vl = df_vl["cell_type"].values
            MLP_overfit = MLP_Classifier(num_hidden=num_hidden, dim_hidden=dim_hidden, classes=total_types, in_features=embedding_dim)
            MLP_overfit.train_MLP_Classifier(X=X_tr,y=y_tr, epochs=100, lr=0.01, batch_size=128, device=device)
            MLP_overfit_train_acc = accuracy_score(y_tr, MLP_overfit.predict(X_tr))
            MLP_overfit_train_bal = balanced_accuracy_score(y_tr, MLP_overfit.predict(X_tr))
            MLP_overfit_val_acc = accuracy_score(y_vl, MLP_overfit.predict(X_vl))
            MLP_overfit_val_bal = balanced_accuracy_score(y_vl, MLP_overfit.predict(X_vl))
            logging.info(f"Overfit check (MLP fit on gmae-train, eval on gmae-val):")
            logging.info(f"  gmae-train acc={MLP_overfit_train_acc:.4f}  bal_acc={MLP_overfit_train_bal:.4f} (n={len(df_tr)})")
            logging.info(f"  gmae-val   acc={MLP_overfit_val_acc:.4f}  bal_acc={MLP_overfit_val_bal:.4f} (n={len(df_vl)})")
            if to_wandb:
                wandb.log({
                    "eval/overfit_train_acc": MLP_overfit_train_acc,
                    "eval/overfit_train_bal": MLP_overfit_train_bal,
                    "eval/overfit_val_acc": MLP_overfit_val_acc,
                    "eval/overfit_val_bal": MLP_overfit_val_bal,
                })
        if to_wandb:
            wandb.log({
                "eval/acc": MLP_acc, "eval/bal_acc": MLP_bal,
            })
        if save_confusion_matrix:
            np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/confusion_matrices/confusion_matrix_{}_{}{}.npy".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), np.array(confusion_matrix(y_test, MLP.predict(x_test), labels=total_types.tolist())))
        if save_embedding_label:
            if embedding== "vector_embedding":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=MLP.predict(x_test))
            if embedding == "projection":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=MLP.predict(x_test))
        if save_model:
            with open("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/ckpts/Classifier/{}_{}.pkl".format(name, method), "wb") as f:
                pickle.dump(MLP, f)
        return MLP_bal
    elif method == "MLR":
            # multi_class='multinomial' uses the cross-entropy loss (softmax)
        # solver='lbfgs' is the default and supports multinomial regression
        MLR = LogisticRegression(multi_class='multinomial', solver='lbfgs')

        # Training
        MLR.fit(X=x_train,y=y_train)

        # Predictions
        MLR_acc = accuracy_score(y_test, MLR.predict(x_test))
        MLR_bal = balanced_accuracy_score(y_test, MLR.predict(x_test))
        logging.info(f"MLPCV      | acc={MLR_acc:.4f}  bal_acc={MLR_bal:.4f}")
        logging.info(f"GraphDINO ref| acc=0.4411  bal_acc=0.3413")
 
        if to_wandb:
            wandb.log({
                "eval/acc": MLR_acc, "eval/bal_acc": MLR_bal,
            })
 
        if save_confusion_matrix:
            np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/confusion_matrices/confusion_matrix_{}_{}{}.npy".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), np.array(confusion_matrix(y_test, MLR.predict(x_test), labels=total_types.tolist())))
        if save_embedding_label:
            if embedding== "vector_embedding":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=MLR.predict(x_test))
            if embedding == "projection":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=MLR.predict(x_test))
        if save_model:
            with open("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/ckpts/Classifier/{}_{}.pkl".format(name, method), "wb") as f:
                pickle.dump(MLR, f)

        return MLR_bal

    elif method == "Hyperbolic_MLP":
        HYP_MLP = PV_MLP_Classifier(k=k,classes=total_types, in_features=embedding_dim, num_hidden=num_hidden, dim_hidden=dim_hidden)
        HYP_MLP.train_PV_MLP_Classifier(X=x_train,y=y_train, epochs=100, lr=0.01, batch_size=128, device=device)
     
        # Predictions
        HYP_MLP_acc = accuracy_score(y_test, HYP_MLP.predict(x_test)) 
        HYP_MLP_bal = balanced_accuracy_score(y_test, HYP_MLP.predict(x_test))

        logging.info(f"HYP_MLRCV      | acc={HYP_MLP_acc:.4f}  bal_acc={HYP_MLP_bal:.4f}")
        logging.info(f"GraphDINO ref| acc=0.4411  bal_acc=0.3413")

        if to_wandb:
            wandb.log({
                "eval/acc": HYP_MLP_acc, "eval/bal_acc": HYP_MLP_bal,
            })
        if save_confusion_matrix:
            np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/confusion_matrices/confusion_matrix_{}_{}{}.npy".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""),np.array(confusion_matrix(y_test, HYP_MLP.predict(x_test), labels=total_types.tolist())))
        if save_embedding_label:
            if embedding== "projection":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=HYP_MLP.predict(x_test))
            if embedding== "vector_embedding":
                np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=HYP_MLP.predict(x_test))
        if save_model:
            PATH ="/user/elias.knack/u27510/ssl_neuron/ssl_neuron/ckpts/Classifier/{}_{}.pt".format(name, method)
            torch.save(HYP_MLP.state_dict(), PATH)
       
        return HYP_MLP_bal

    elif method == "ridge":
        clf_ridge = RidgeClassifierCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
        clf_ridge.fit(x_train, y_train)
        ridge_acc = accuracy_score(y_test, clf_ridge.predict(x_test))
        ridge_bal = balanced_accuracy_score(y_test, clf_ridge.predict(x_test))

        

        logging.info(f"RidgeCV      | acc={ridge_acc:.4f}  bal_acc={ridge_bal:.4f}")
        logging.info(f"GraphDINO ref| acc=0.4411  bal_acc=0.3413")

        # Overfitting check: fit Ridge on gmae-train neurons, test on gmae-val neurons
        df_tr = df[df["gmae_split"] == "train"].reset_index(drop=True)
        df_vl = df[df["gmae_split"] == "val"].reset_index(drop=True)
        if len(df_tr) > 10 and len(df_vl) > 10:
            X_tr = np.stack(df_tr["emb"].values)
            y_tr = df_tr["cell_type"].values
            X_vl = np.stack(df_vl["emb"].values)
            y_vl = df_vl["cell_type"].values
            clf_overfit = RidgeClassifierCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
            clf_overfit.fit(X_tr, y_tr)
            ridge_overfit_train_acc = accuracy_score(y_tr, clf_overfit.predict(X_tr))
            ridge_overfit_train_bal = balanced_accuracy_score(y_tr, clf_overfit.predict(X_tr))
            ridge_overfit_val_acc = accuracy_score(y_vl, clf_overfit.predict(X_vl))
            ridge_overfit_val_bal = balanced_accuracy_score(y_vl, clf_overfit.predict(X_vl))
            logging.info(f"Overfit check (Ridge fit on gmae-train, eval on gmae-val):")
            logging.info(f"  gmae-train acc={ridge_overfit_train_acc:.4f}  bal_acc={ridge_overfit_train_bal:.4f} (n={len(df_tr)})")
            logging.info(f"  gmae-val   acc={ridge_overfit_val_acc:.4f}  bal_acc={ridge_overfit_val_bal:.4f} (n={len(df_vl)})")
            if to_wandb:
                wandb.log({
                    "eval/overfit_train_acc": ridge_overfit_train_acc,
                    "eval/overfit_train_bal": ridge_overfit_train_bal,
                    "eval/overfit_val_acc": ridge_overfit_val_acc,
                    "eval/overfit_val_bal": ridge_overfit_val_bal,
                })
        if to_wandb:
            wandb.log({
                "eval/acc": ridge_acc, "eval/bal_acc": ridge_bal,
            })
        if save_confusion_matrix:
            np.save("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/confusion_matrices/confusion_matrix_{}_{}{}.npy".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), np.array(confusion_matrix(y_test, clf_ridge.predict(x_test), labels=total_types.tolist())))
        if save_embedding_label:
            np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}{}.npz".format(name, method, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test, predicted_labels=clf_ridge.predict(x_test))
        if save_model:
            with open("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/ckpts/Classifier/{}_{}.pkl".format(name, method), "wb") as f:
                pickle.dump(clf_ridge, f)

        return ridge_bal
            
    elif method=='only_true_labels':
        
        np.savez("/user/elias.knack/u27510/ssl_neuron/ssl_neuron/data/embeddings_with_labels/{}_{}.npz".format(name, ("_"+name_appendix) if name_appendix is not None else ""), embeddings=x_test, true_labels=y_test)
        return 0
    else:
        print('no method selected')


class MLP_Classifier(nn.Module):
    def __init__(self, num_hidden, dim_hidden, classes, in_features: int):
        super().__init__()
        if isinstance(classes, torch.Tensor):
            self.classes = classes.cpu().numpy()
        else:
            self.classes = np.array(classes)
        if num_hidden is None or num_hidden == 0:
            self.model=nn.Sequential(nn.Linear(in_features=in_features, out_features=len(classes)))
        else:
            hidden_layers=[nn.Linear(in_features=in_features, out_features=dim_hidden), nn.GELU()]
            for i in range(num_hidden-1):
                hidden_layers.append(nn.Linear(in_features=dim_hidden, out_features=dim_hidden))
                hidden_layers.append(nn.GELU())
            self.model=nn.Sequential(*hidden_layers, nn.Linear(in_features=dim_hidden, out_features=len(classes)))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)

        return logits
    def predict(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
            return (torch.tensor(self.classes)[preds.cpu()]).numpy()
        else:
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
            return torch.tensor(self.classes)[preds.cpu()]

    
    def train_MLP_Classifier(self, X, y, epochs=100, lr=0.01, batch_size=64, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
        """
        Trains the PVManifoldMLR using precalculated embeddings.
        Accepts string labels by factorizing them and returns a wrapper with a
        sklearn-like `predict` that returns labels in the original form.

        Args:
            X: np.array or torch.Tensor of shape [N, embedding_dim]
            y: np.array or torch.Tensor of shape [N] (integer or string labels)
            num_classes: Total unique cell types (if None, inferred from y)
            k: Curvature (must be negative)
        """
        # 1. Prepare Data
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        # Work on a numpy view of y to detect string/object dtypes
        if isinstance(y, torch.Tensor):
            y_arr = y.cpu().numpy()
        else:
            y_arr = np.array(y)

        # Detect string/object labels and factorize
        sorter=np.argsort(self.classes)
        y_indices = sorter[np.searchsorted(self.classes, y_arr, sorter=sorter)]
        identity=np.eye(len(self.classes))
        y_vec=identity[y_indices]
        y_tensor = torch.tensor(y_vec, dtype=torch.float32)
        dataset = TensorDataset(X, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 2. Initialize Layer
        self.model.to(device)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # 3. Training Loop
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                
                loss.backward()
                # Gradient clipping is highly recommended for hyperbolic layers
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
            #     epoch_loss += loss.item()
            #     _, predicted = logits.max(1)
            #     total += batch_y.size(0)
            #     correct += predicted.eq(batch_y).sum().item()

            # if (epoch + 1) % 10 == 0 or epoch == 0:
            #     acc = 100. * correct / total
            #     print(f"Epoch {epoch+1:3d}: Loss = {epoch_loss/len(loader):.4f}, Acc = {acc:.2f}%")
    def predict(self,X: torch.Tensor):
        """Predict class labels using a PVManifoldMLR model.

        This mirrors sklearn.linear_model.LogisticRegression.predict:
        - computes scores via the PVManifoldMLR forward pass
        - returns the class with maximum score per sample

        Args:
            model: trained PVManifoldMLR model
            X: input tensor of shape [n_samples, n_features]
            classes: optional array-like of class labels corresponding to model outputs

        Returns:
            Tensor of predicted class indices or class labels.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(X, dtype=torch.float32)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        X = X.to(device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        return self.classes[preds]
