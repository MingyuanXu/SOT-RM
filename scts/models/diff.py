from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional

import pytorch_lightning as pl
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, OneCycleLR
from ..comparm import GP 
import math 
from scipy.spatial.transform import Rotation
from ..util.functional import bonds_from_adj, adj_from_edges, one_hot_encode_tensor,adj_from_node_mask
from .TSGen import TSGen

from ..util.tokeniser import Vocabulary

_T = torch.Tensor
_BatchT = dict[str, _T]


class TS_lightning(pl.LightningModule):
    def __init__(
        self,
        gen: TSGen,
        vocab: Vocabulary,
        lr: float,
        coord_scale: float = 1.0,
        energy_loss_weight: float = 1.0,
        edge_loss_weight: float = 1.0,
        coord_loss_weight: float = 1.0,
        sc_loss_weight: float = 1.0,
        use_ema: bool = True,
        lr_schedule: str = "constant",
        warm_up_steps: Optional[int] = None,
        total_steps: Optional[int] = None,
        max_steps: int = 128,
        eps: float = 1e-5,
        add_shortcut: bool = False,
        add_noncond_loss: bool = False,
        self_cond=False,
        target="velocity",
        with_dispersive_loss: bool = False,
    ):
        super().__init__()

        if lr_schedule not in ["constant", "one-cycle","decay"]:
            raise ValueError(f"LR scheduler {lr_schedule} not supported. Supported are `constant` or `one-cycle`.")

        if lr_schedule == "one-cycle" and total_steps is None:
            raise ValueError("total_steps must be provided when using the one-cycle LR scheduler.")

        if lr_schedule == "one-cycle" and warm_up_steps is not None:
            print("Note: warm_up_steps is currently ignored if schedule is one-cycle")

        self.gen = gen
        self.vocab = vocab
        self.lr = lr
        self.coord_scale = coord_scale
        
        self.energy_loss_weight = energy_loss_weight
        self.edge_loss_weight = edge_loss_weight
        self.coord_loss_weight = coord_loss_weight
        self.sc_loss_weight = sc_loss_weight

        self.lr_schedule = lr_schedule
        self.warm_up_steps = warm_up_steps
        self.total_steps = total_steps
        
        self.max_steps = max_steps
        self.add_shortcut = add_shortcut
        self.eps=eps
        self.target=target
        self.with_dispersive_loss = with_dispersive_loss
        self.add_noncond_loss = add_noncond_loss
        self.self_cond=self_cond

        if use_ema:
            avg_fn = torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
            ema_gen = torch.optim.swa_utils.AveragedModel(gen, multi_avg_fn=avg_fn)

        self.ema_gen = ema_gen if use_ema else None
        self.eval_metrics={"RMSD":[],"DE":[]}
        if self.add_noncond_loss:
            self.eval_metrics["RMSD_no_cond"]=[]

        self._init_params()
    
    def prepare_shortcut_target(self, atomics, redges, pedges, x, z, masks, rcoords=None, pcoords=None, self_cond=False):
        # step1, sample dt
        FORCE_DT=-1
        FORCE_T=-1
        batch_size=x.shape[0]
        bootstrap_batch_size=batch_size
        log2_sections=int(math.log2(self.max_steps))

        dt_base = torch.repeat_interleave(log2_sections - 1 - torch.arange(log2_sections), bootstrap_batch_size // log2_sections)
        dt_base = torch.cat([dt_base, torch.zeros(bootstrap_batch_size-dt_base.shape[0],)])

        force_dt_vec = torch.ones(bootstrap_batch_size) * FORCE_DT

        dt_base = torch.where(force_dt_vec != -1, force_dt_vec, dt_base).to(x)
        dt_base=dt_base[:,None]
        #print ('dt_base',dt_base.shape)

        dt = 1 / (2 ** (dt_base)) # [1, 1/2, 1/8, 1/16, 1/32]

        dt_base_bootstrap = dt_base+1

        dt_bootstrap=dt/2

        # step2, sample timesteps t
        dt_sections = 2**dt_base

        t = torch.cat([
            torch.randint(low=0, high=int(val.item()), size=(1,)).float()
            for val in dt_sections
            ]).to(x)
        
        t=t[:,None]

        t = t/dt_sections

        force_t_vec =  torch.ones_like(t,dtype=torch.float32).to(x) * FORCE_T
        t=torch.where(force_t_vec != -1, force_t_vec, t).to(x)

        # step3, generate bootstrap targets:

        t_bootstrap=t.unsqueeze(-1).tile((1,x.shape[1],1))
        dt_base_bootstrap=dt_base_bootstrap.unsqueeze(-1).tile((1,x.shape[1],1))

        x_t1=t_bootstrap*x+(1-t_bootstrap)*z
        
        with torch.no_grad():
            v_t1,Ea_t1,edges_t1,_=self(atomics, redges, pedges,
                       x_t1,t_bootstrap, dt_base_bootstrap.long(), masks,
                        rcoords, pcoords, training=False, self_cond=self_cond)
        
        dt_bootstrap=dt_bootstrap.unsqueeze(-1).tile((1,x.shape[1],1))
        t2_bootstrap=t_bootstrap+dt_bootstrap

        x_t2=x_t1+dt_bootstrap*v_t1

        with torch.no_grad():
            v_t2,Ea_t2,edges_t2,_=self(atomics,redges,pedges,x_t2,t2_bootstrap,dt_base_bootstrap.long(),masks,
                               rcoords, pcoords, training=False, self_cond=self_cond)
        #print ('dt_base_bootstrap',dt_base_bootstrap.view(-1))
        #print ('dt_bootstrap',dt_bootstrap.view(-1))
        v_target=(v_t1+v_t2)/2
        shortcut_xt=x_t1
        shortcut_target=v_target
        shortcut_t=t_bootstrap
        shortcut_dt=dt_base_bootstrap.long()-1
        shortcut_Ea= (Ea_t1+Ea_t2)/2
        shortcut_edges=(edges_t1+edges_t2)/2
        return shortcut_xt, shortcut_t,shortcut_dt, shortcut_target, shortcut_Ea, shortcut_edges
    
    def prepare_flow_matching_target(self,x,z):
        FORCE_T=-1

        # step4, generate flow-matching targets:
        t=torch.randint(low=0, high=int(self.max_steps), size=(x.shape[0],)).float().to(x)
        t=t/self.max_steps
        force_t_vec=torch.ones(x.shape[0],dtype=torch.float32).to(x) * FORCE_T
        t=torch.where(force_t_vec != -1, force_t_vec, t).to(x)
        t=t[:,None,None].tile((1,x.shape[1],1))
        
        flow_xt=(x*t+(1-t)*z)
        
        if self.target=="velocity":
            flow_target=x-z
        else:
            flow_target=x
        
        flow_t=t
        dt_flow=int(math.log2(self.max_steps))
        dt_base=(torch.ones(x.shape[0],dtype=torch.long)*dt_flow).to(x)
        flow_dt=dt_base[:,None,None].tile((1,x.shape[1],1)).long()
        return flow_xt, flow_t, flow_dt, flow_target

    def forward(self, atomics, redges, pedges, tscoords, t, dt, masks, rcoords=None, pcoords=None, training=False, self_cond=True):

        # Whether to use the EMA version of the model or not
        if not training and self.ema_gen is not None:
            model = self.ema_gen
        else:
            model = self.gen

        self_cond_coords = None
        
        if self_cond:
            with torch.no_grad():
                self_cond_coords, _, _, _ = model(atomics, redges, pedges,tscoords, t, dt, masks, rcoords = rcoords, pcoords=pcoords)

        coords, E_a, edges, middle_outputs = model(atomics,redges,pedges,
                tscoords,t,dt,masks,
                rcoords=rcoords,pcoords=pcoords,self_cond_coords=self_cond_coords
            )
        return coords, E_a, edges, middle_outputs

    @staticmethod
    def flatten_batch(batch):
        max_atoms_in_batch= batch["natoms"].max().item()
        for key, value in batch.items():
            
            value = value.reshape(-1, *value.shape[2:])
            if "coords" in key or "atomics" in key or "noise" in key:
                value = value [:,:max_atoms_in_batch,:]
            elif "adjs" in key:
                value = value [:,:max_atoms_in_batch,:max_atoms_in_batch,:]
            elif "masks" in key:
                value = value [:,:max_atoms_in_batch]
            else:
                pass 

            batch[key] = value
        return batch
    
    def training_step(self, batch, b_idx):
        batch=self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges,tsedges = batch["radjs"],batch["padjs"],batch["tsadjs"]
        tscoords,rcoords,pcoords = batch["tscoords"],batch["rcoords"],batch["pcoords"]
        noise_coords = batch["noise"]
        masks = batch["masks"]
        
        #Prepare the target for shortcut
        if self.self_cond and torch.rand(1).item()>0.5:
            self_cond_flag=True
        else:
            self_cond_flag=False

        if self.add_shortcut:
            shortcut_xt, shortcut_t, shortcut_dt, shortcut_target,shorcut_Ea,shortcut_edges\
                = self.prepare_shortcut_target(atomics,redges, pedges,
                tscoords, noise_coords, masks, rcoords=rcoords, pcoords=pcoords, self_cond=self_cond_flag)
            
            sc_pred_coords,sc_pred_E_a, sc_pred_edges, sc_middle_outputs = self(
                atomics, redges, pedges,
                shortcut_xt, shortcut_t, shortcut_dt, masks,
                rcoords=rcoords, pcoords=pcoords, training=True, self_cond=self_cond_flag
            )

            if self.add_noncond_loss:
                sc_pred_coords_no_cond,sc_pred_E_a_no_cond, sc_pred_edges_no_cond, sc_middle_outputs_no_cond = self(
                    atomics, redges, pedges,
                    shortcut_xt, shortcut_t, shortcut_dt, masks,
                    rcoords=None, pcoords=None, training=True, self_cond=self_cond_flag
                )

        flow_xt, flow_t, flow_dt, flow_target\
              = self.prepare_flow_matching_target(tscoords, noise_coords)
        
        fm_pred_coords, fm_pred_E_a, fm_pred_edges, fm_middle_outputs = self(
            atomics, redges, pedges,
            flow_xt, flow_t, flow_dt, masks,
            rcoords=rcoords, pcoords=pcoords, training=True,self_cond=self_cond_flag
        )
        
        if self.add_noncond_loss:
            fm_pred_coords_no_cond, fm_pred_E_a_no_cond, fm_pred_edges_no_cond, fm_middle_outputs_no_cond = self(
                atomics, redges, pedges,
                flow_xt, flow_t, flow_dt, masks,
                rcoords=None, pcoords=None, training=True,self_cond=self_cond_flag,
            )

        if self.add_shortcut:
            sc_coord_loss=self._coords_loss(shortcut_target, sc_pred_coords, masks)
            sc_coord_disp_loss,sc_feat_disp_loss = self._dispersive_loss(sc_middle_outputs, tau=0.07)            

            #sc_ea_loss = self._energy_loss(shorcut_Ea, sc_pred_E_a)
            #sc_edge_loss = self._bonds_loss(shortcut_edges, sc_pred_edges, masks)

        fm_coord_loss = self._coords_loss(flow_target, fm_pred_coords, masks)
        fm_coord_disp_loss,fm_feat_disp_loss=self._dispersive_loss(fm_middle_outputs, tau=0.07)
        
        #fm_ea_loss = self._energy_loss(E_a, fm_pred_E_a)
        #fm_edge_loss = self._bonds_loss(tsedges,fm_pred_edges, masks)
        #print ('loss',fm_coord_loss,fm_ea_loss,fm_edge_loss)

        losses = {"FM_coords": fm_coord_loss.mean()}
        
        if self.with_dispersive_loss:
            losses["FM_coord_disp"] = fm_coord_disp_loss
            losses["FM_feat_disp"] = fm_feat_disp_loss
                  #"FM_energy": fm_ea_loss.mean(),
                  #"FM_bonds": fm_edge_loss.mean()}
        
        if self.add_shortcut:
            losses["SC_coords"] = sc_coord_loss.mean()
            if self.with_dispersive_loss:
                losses["SC_coord_disp"] = sc_coord_disp_loss
                losses["SC_feat_disp"] = sc_feat_disp_loss
        
            #losses["SC_energy"] = sc_ea_loss.mean()
            #losses["SC_bonds"] = sc_edge_loss.mean()
        
        if self.add_noncond_loss:
            fm_coord_loss_no_cond = self._coords_loss(flow_target, fm_pred_coords_no_cond, masks)
            losses["FM_coords_no_cond"] = fm_coord_loss_no_cond.mean()
            if self.add_shortcut:
                sc_coord_loss_no_cond = self._coords_loss(shortcut_target, sc_pred_coords_no_cond, masks)
                losses["SC_coords_no_cond"] = sc_coord_loss_no_cond.mean()

        total_loss =losses["FM_coords"]*1        

        if self.with_dispersive_loss:
            total_loss += (losses["FM_coord_disp"] + losses["FM_feat_disp"]) * 0.0001
        
        if self.add_shortcut:
            #total_loss += (losses["SC_bonds"]*self.edge_loss_weight + losses["SC_energy"]*self.energy_loss_weight + losses["SC_coords"]*self.coord_loss_weight)* self.sc_loss_weight
            total_loss +=  losses["SC_coords"]* self.sc_loss_weight
            if self.with_dispersive_loss:
                total_loss += (losses["SC_coord_disp"] + losses["SC_feat_disp"]) * 0.0001 * self.sc_loss_weight

        if self.add_noncond_loss:
            total_loss += losses["FM_coords_no_cond"]
            if self.add_shortcut:
                total_loss += losses["SC_coords_no_cond"]

        for name, loss_val in losses.items():
            self.log(f"train-{name}", loss_val.mean(), on_step=True, logger=True)

        self.log("train-loss", total_loss.mean(), prog_bar=True, on_step=True, logger=True)

        return total_loss

    def _coords_loss(self, target, predicted,masks):
        atom_masks=masks.bool()
        coord_loss= F.mse_loss(predicted[atom_masks], target[atom_masks],reduction="none")
        return coord_loss 
    
    def _energy_loss(self, target, predicted):
        energy_loss= F.mse_loss(predicted.view(-1), target.view(-1),reduction="none")
        return energy_loss
    
    def _bonds_loss(self, target, predicted, masks,eps= 1e-3):
        bonds = torch.argmax(target, dim=-1)
        batch_size, num_atoms, _, _ = predicted.size()

        bond_loss = F.cross_entropy(predicted.flatten(0, 2), bonds.flatten(0, 2), reduction="none")
        bond_loss = bond_loss.unflatten(0, (batch_size, num_atoms, num_atoms))

        #print ('masks in bond_loss', masks.shape,masks.type(), bond_loss.shape)
        adj_matrix = adj_from_node_mask(masks, self_connect=True)
        n_bonds = adj_matrix.sum(dim=(1, 2)) + eps

        bond_loss = (bond_loss * adj_matrix).sum(dim=(1, 2)) / n_bonds
        return bond_loss    

    def _dispersive_loss(self,middle_output,tau=0.07):
        """
        Calculate the dispersive loss based on the middle output of the model.
        This is a placeholder function and should be implemented based on the specific requirements.
        """
        # Example implementation, replace with actual logic
        middle_coords,middle_feats=middle_output
        middle_coords=middle_coords.reshape(middle_coords.shape[0],-1)
        middle_coords=F.normalize(middle_coords, dim=-1)  # L2 normalization

        middle_feats=middle_feats.reshape(middle_feats.shape[0],-1)
        middle_feats=F.normalize(middle_feats, dim=-1)  # L2 normalization

        coords_pdist=torch.pdist(middle_coords, p=2)**2
        feats_pdist=torch.pdist(middle_feats, p=2)**2

        coords_disp_loss = torch.log(torch.mean(torch.exp(-coords_pdist/tau)))
        feats_disp_loss = torch.log(torch.mean(torch.exp(-feats_pdist/tau)))
        
        return coords_disp_loss,feats_disp_loss

    def on_train_batch_end(self,output, batch, b_idx):
        if self.ema_gen is not None:
            self.ema_gen.update_parameters(self.gen)

    def _generate(self, atomics, redges, pedges, z, masks, rcoords=None, pcoords=None, inference_steps=128, eps=1e-5, self_cond=False):
        time_points = np.linspace(0, 1, inference_steps + 1).tolist()
        dt=1.0/inference_steps
        coords=z.clone().detach()
       
        for i in range(inference_steps):
            t = time_points[i]
            time = torch.ones((*z.shape[:-1],1)).to(z)*t
            dt_base = torch.ones_like(time)*math.log2(inference_steps)
            #print ('time',time.shape, 'dt_base', dt_base.shape)
            dt_base=dt_base.long()
            with torch.no_grad():
                if self.target!="velocity":
                    pred_coords,pred_Ea,pred_edges, _ = self(
                        atomics, redges, pedges,
                        coords, time, dt_base, masks,
                        rcoords=rcoords, pcoords=pcoords, training=False, self_cond = self_cond 
                    )
                    v=(pred_coords-coords)/(1-time+eps)

                else:
                    v, pred_Ea, pred_edges, _ = self(
                        atomics, redges, pedges,
                        coords, time, dt_base, masks,
                        rcoords=rcoords, pcoords=pcoords, training=False, self_cond = self_cond
                    )

                coords = coords + dt * v

        tscoords = coords * self.coord_scale

        predicted = {"tscoords": tscoords}
        return predicted

    def validation_step(self, batch, b_idx):
        batch= self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges = batch["radjs"],batch["padjs"]
        noise = batch["noise"]
        masks = batch["masks"]
        rcoords, pcoords = batch["rcoords"], batch["pcoords"]

        predicted = self._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps = self.max_steps, self_cond = self.self_cond)

        if self.add_noncond_loss:
            predicted_without_cond = self._generate(atomics, redges, pedges, noise, masks, rcoords=None, pcoords=None, inference_steps = self.max_steps, self_cond = self.self_cond)

        target={"tscoords": batch["tscoords"]*self.coord_scale}

        rmsds= self.conf_rmsd( predicted["tscoords"], target["tscoords"], masks )    

        if self.add_noncond_loss:
            rmsds_no_cond= self.conf_rmsd(predicted_without_cond["tscoords"], target["tscoords"], masks)    
            self.eval_metrics["RMSD_no_cond"].extend(rmsds_no_cond)    

        #de= torch.abs(target["E_a"].view(-1)-predicted["E_a"].view(-1)).view(-1).cpu().numpy().tolist()

        self.eval_metrics["RMSD"].extend(rmsds)
        #self.eval_metrics["DE"].extend(de)

        return         

    def conf_rmsd(self, predicted_coords, target_coords, masks):
        """
        Calculate the RMSD between predicted and target coordinates.
        """

        nconfs= predicted_coords.shape[0]
        atom_masks = masks.bool()
        rmsds=[]

        for i in range(nconfs):            
            p=predicted_coords[i][atom_masks[i]].clone().detach().cpu().numpy()
            q= target_coords[i][atom_masks[i]].clone().detach().cpu().numpy()
            p = p - p.mean(axis=0, keepdims=True)
            q = q - q.mean(axis=0, keepdims=True)

            rotation,_ = Rotation.align_vectors(p, q)
            aligned_q=rotation.apply(q)
            rmsd = np.sqrt(np.sum((p - aligned_q) ** 2, axis=-1).mean()/3)
            rmsds.append(rmsd)
        return rmsds

    def on_validation_epoch_end(self):
        rmsd=self.eval_metrics["RMSD"]
        if len(rmsd) == 0:
            rmsd_mean, rmsd_median, rmsd_std = float("inf"), float("inf"), float("inf")
        else:
            rmsd_mean, rmsd_median, rmsd_std = np.mean(rmsd), np.median(rmsd), np.std(rmsd)

        #de_mean, de_median, de_std = np.mean(self.eval_metrics["DE"]), np.median(self.eval_metrics["DE"]), np.std(self.eval_metrics["DE"])

        log_metrics = {
            "rmsd_mean": rmsd_mean,
            "rmsd_median": rmsd_median,
            "rmsd_std": rmsd_std,
        }

        if self.add_noncond_loss:
            rmsd_no_cond=self.eval_metrics["RMSD_no_cond"]
            if len(rmsd_no_cond) == 0:
                rmsd_mean_no_cond, rmsd_median_no_cond, rmsd_std_no_cond = float("inf"), float("inf"), float("inf")
            else:
                rmsd_mean_no_cond, rmsd_median_no_cond, rmsd_std_no_cond = np.mean(rmsd_no_cond), np.median(rmsd_no_cond), np.std(rmsd_no_cond)

            log_metrics.update({
                "rmsd_mean_no_cond": rmsd_mean_no_cond,
                "rmsd_median_no_cond": rmsd_median_no_cond,
                "rmsd_std_no_cond": rmsd_std_no_cond,
            })

        for key, value in log_metrics.items():
            progbar = True if "rmsd_mean" in key else False
            self.log(f"val-{key}", value, on_epoch=True, logger=True, prog_bar=progbar,sync_dist=True)

        self.eval_metrics = {"RMSD": []}  # Reset metrics for next epoch

        if self.add_noncond_loss:
            self.eval_metrics["RMSD_no_cond"] = []

        return 

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()

    def predict_step(self, batch, batch_idx, ):
        batch= self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges = batch["radjs"],batch["padjs"]
        noise = batch["noise"]
        masks = batch["masks"]
        rcoords, pcoords = batch["rcoords"], batch["pcoords"]

        predicted = self._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=self.default_inference_steps, self_cond = self.self_cond)

        nts=predicted["tscoords"].shape[0]
        generated=[]
        
        for i in range(nts):
            natoms=masks[i].sum()
            indices= torch.argmax(atomics[i], dim=-1)[:natoms].cpu().numpy()
            tokens = self.vocab.tokens_from_indices(indices)
            conf = predicted["tscoords"][i][:natoms].cpu().numpy()
            generated.append((natoms,tokens,conf))
        return generated

    def configure_optimizers(self):

        opt = torch.optim.Adam(
            self.gen.parameters(),
            lr=self.lr,
            amsgrad=True,
            foreach=True,
            weight_decay=0.0
        )

        if self.lr_schedule == "constant":
            warm_up_steps = 0 if self.warm_up_steps is None else self.warm_up_steps
            scheduler = LinearLR(opt, start_factor=1e-2, total_iters=warm_up_steps)
            config = {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
            }
        elif self.lr_schedule == "decay":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode='min', factor=0.8, patience=20, min_lr=1e-8
            )
            config = {
                "optimizer": opt,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",  # ReduceLROnPlateau通常按epoch调整
                    "monitor": "val-rmsd_mean",  # 监控验证集RMSD均值
                    "strict": False,
                }
            }

        # TODO could use warm_up_steps to shift peak of one cycle
        elif self.lr_schedule == "one-cycle":
            scheduler = OneCycleLR(opt, max_lr=self.lr, total_steps=self.total_steps, pct_start=0.3)
            config = {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
            }
        else:
            raise ValueError("Only `constant`, `one-cycle`, `decay` LR schedules are supported.")
        return config

    def _init_params(self):
        for p in self.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_uniform_(p)
        return 