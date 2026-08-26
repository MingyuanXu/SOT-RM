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
from .TrajGen import TrajGen

from ..util.tokeniser import Vocabulary

_T = torch.Tensor
_BatchT = dict[str, _T]


class Traj_lightning(pl.LightningModule):
    def __init__(
        self,
        trajgen: TrajGen,
        vocab: Vocabulary,
        lr: float,
        coord_scale: float = 1.0,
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
        n_frames=8,
    ):
        super().__init__()

        if lr_schedule not in ["constant", "one-cycle","decay"]:
            raise ValueError(f"LR scheduler {lr_schedule} not supported. Supported are `constant` or `one-cycle`.")

        if lr_schedule == "one-cycle" and total_steps is None:
            raise ValueError("total_steps must be provided when using the one-cycle LR scheduler.")

        if lr_schedule == "one-cycle" and warm_up_steps is not None:
            print("Note: warm_up_steps is currently ignored if schedule is one-cycle")

        self.trajgen = trajgen
        self.vocab = vocab
        self.lr = lr
        self.coord_scale = coord_scale
        
        self.coord_loss_weight = coord_loss_weight
        self.sc_loss_weight = sc_loss_weight

        self.lr_schedule = lr_schedule
        self.warm_up_steps = warm_up_steps
        self.total_steps = total_steps
        
        self.max_steps = max_steps
        self.add_shortcut = add_shortcut
        self.add_noncond_loss = add_noncond_loss

        self.eps=eps
        self.n_frames=n_frames
        if use_ema:
            avg_fn = torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
            ema_gen = torch.optim.swa_utils.AveragedModel(self.trajgen, multi_avg_fn=avg_fn)

        self.ema_gen = ema_gen if use_ema else None

        self.eval_metrics={"RMSD":[],"DE":[]}
        if self.add_noncond_loss:
            self.eval_metrics["RMSD_without_cond"]=[]

        self._init_params()
    
    def prepare_shortcut_target(self, atomics, redges, pedges, x, z, masks, rcoords=None, pcoords=None):
        """
        atomics : [B, N, n_node_feats]
        redges: [B, N, N, n_edge_feats]
        pedges: [B, N, N, n_edge_feats]
        x: [B, n_frames, N, 3]
        z: [B, n_frames, N, 3]
        masks: [B, N]
        rcoords: [B, N, 3]
        pcoords: [B, N, 3]
        """

        # step1, sample dt
        FORCE_DT=-1
        FORCE_T=-1
        batch_size=x.shape[0]
        n_frames=x.shape[1]
        bootstrap_batch_size=batch_size
        log2_sections=int(math.log2(self.max_steps))

        dt_base = torch.repeat_interleave(log2_sections - 1 - torch.arange(log2_sections), bootstrap_batch_size // log2_sections)
        dt_base = torch.cat([dt_base, torch.zeros(bootstrap_batch_size-dt_base.shape[0],)])

        force_dt_vec = torch.ones(bootstrap_batch_size) * FORCE_DT

        dt_base = torch.where(force_dt_vec != -1, force_dt_vec, dt_base).to(x)
        dt_base=dt_base[:, None]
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
        
        t=t[:, None]

        t = t/dt_sections

        force_t_vec =  torch.ones_like(t,dtype=torch.float32).to(x) * FORCE_T
        t=torch.where(force_t_vec != -1, force_t_vec, t).to(x)

        # step3, generate bootstrap targets:

        t_bootstrap = t.unsqueeze(-1).tile((1,x.shape[2],1))
        
        dt_base_bootstrap=dt_base_bootstrap.unsqueeze(-1).tile((1,x.shape[2],1))

        t_bootstrap_expand=t_bootstrap.unsqueeze(1).tile((1,n_frames,1,1))
        
        x_t1=t_bootstrap_expand*x+(1-t_bootstrap_expand)*z
        
        with torch.no_grad():
            v_t1,f_t1,e_t1 = self(atomics, redges, pedges,
                       x_t1,t_bootstrap, dt_base_bootstrap.long(), masks,
                        rcoords, pcoords, training=False)
        
        dt_bootstrap=dt_bootstrap.unsqueeze(-1).tile((1,x.shape[2],1))
        t2_bootstrap=t_bootstrap+dt_bootstrap

        dt_bootstrap_expand=dt_bootstrap.unsqueeze(1).tile((1,n_frames,1,1))
        x_t2=x_t1+dt_bootstrap_expand*v_t1

        with torch.no_grad():
            v_t2,f_t2,e_t2 = self(atomics,redges,pedges,x_t2,t2_bootstrap,dt_base_bootstrap.long(),masks,
                               rcoords, pcoords, training=False)

        v_target=(v_t1+v_t2)/2
        shortcut_xt=x_t1
        shortcut_target=v_target
        shortcut_t=t_bootstrap
        shortcut_dt=dt_base_bootstrap.long()-1

        return shortcut_xt, shortcut_t, shortcut_dt, shortcut_target
    
    def prepare_flow_matching_target(self,x,z):
        FORCE_T=-1
        n_frames=x.shape[1]
        # step4, generate flow-matching targets:
        t=torch.randint(low=0, high=int(self.max_steps), size=(x.shape[0],)).float().to(x)
        t=t/self.max_steps
        force_t_vec=torch.ones(x.shape[0],dtype=torch.float32).to(x) * FORCE_T
        t=torch.where(force_t_vec != -1, force_t_vec, t).to(x)

        t=t[:,None,None].tile((1,x.shape[2],1))

        t_expand=t.unsqueeze(1).tile((1,n_frames,1,1))
        flow_xt=(x*t_expand+(1-t_expand)*z)
    
        flow_target=x-z
        
        flow_t=t
        dt_flow=int(math.log2(self.max_steps))
        dt_base=(torch.ones(x.shape[0],dtype=torch.long)*dt_flow).to(x)
        flow_dt=dt_base[:,None,None].tile((1,x.shape[2],1)).long()

        return flow_xt, flow_t, flow_dt, flow_target

    def forward(self, atomics, redges, pedges, trajcoords, t, dt, masks, rcoords=None, pcoords=None,  training=False):

        # Whether to use the EMA version of the model or not
        if not training and self.ema_gen is not None:
            model = self.ema_gen
        else:
            model = self.trajgen

        coords,nodes,edges = model(atomics,redges,pedges,
                trajcoords,t,dt,masks,
                rcoords=rcoords,pcoords=pcoords,
            )

        return coords, nodes, edges

    @staticmethod
    def flatten_batch(batch):
        max_atoms_in_batch= batch["natoms"].max().item()
        for key, value in batch.items():
            
            value = value.reshape(-1, *value.shape[2:])
            #if "coords" in key or "atomics" in key or "noise" in key:
            if key in ['rcoords','pcoords','atomics',]:
                value = value [:,:max_atoms_in_batch,:]
            elif "adjs" in key:
                value = value [:,:max_atoms_in_batch,:max_atoms_in_batch,:]
            elif "masks" in key:
                value = value [:,:max_atoms_in_batch]
            elif key in ['trajcoords','noisecoords']:
                value = value [:,:,:max_atoms_in_batch,:]
            else:
                pass 

            batch[key] = value
        return batch
    
    def training_step(self, batch, b_idx):
        batch=self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges = batch["radjs"],batch["padjs"]
        trajcoords,rcoords,pcoords = batch["trajcoords"],batch["rcoords"],batch["pcoords"]
        noisecoords = batch["noisecoords"]
        masks = batch["masks"]
        
        #Prepare the target for shortcut
        if self.add_shortcut:
            shortcut_xt, shortcut_t, shortcut_dt, shortcut_target\
                = self.prepare_shortcut_target(atomics,redges, pedges,
                trajcoords, noisecoords, masks, rcoords=rcoords, pcoords=pcoords)

            sc_pred_coords, sc_pred_nodes, sc_pred_edges = self(
                atomics, redges, pedges,
                shortcut_xt, shortcut_t, shortcut_dt, masks,
                rcoords=rcoords, pcoords=pcoords, training=True
            )

            sc_pred_coords_without_cond, sc_pred_nodes_without_cond, sc_pred_edges_cond = self(
                atomics, redges, pedges,
                shortcut_xt, shortcut_t, shortcut_dt, masks,
                rcoords=None, pcoords=None, training=True
            )

        flow_xt, flow_t, flow_dt, flow_target\
              = self.prepare_flow_matching_target(trajcoords, noisecoords)

        fm_pred_coords, fm_pred_nodes, fm_pred_edges = self(
            atomics, redges, pedges,
            flow_xt, flow_t, flow_dt, masks,
            rcoords=rcoords, pcoords=pcoords, training=True,
        )

        fm_pred_coords_without_cond, fm_pred_nodes_without_cond, fm_pred_edges_cond = self(
            atomics, redges, pedges,
            flow_xt, flow_t, flow_dt, masks,
            rcoords=None, pcoords=None, training=True,
        )
        
        if self.add_shortcut:
            sc_coord_loss=self._coords_loss(shortcut_target, sc_pred_coords, masks)          

        fm_coord_loss = self._coords_loss(flow_target, fm_pred_coords, masks)

        losses = {"FM_coords": fm_coord_loss.mean()}
        
        if self.add_shortcut:
            losses["SC_coords"] = sc_coord_loss.mean()

        total_loss =losses["FM_coords"]*1
        
        if self.add_shortcut:
            total_loss +=  losses["SC_coords"]* self.sc_loss_weight
        
        if self.add_noncond_loss:
            fm_coord_loss_without_cond = self._coords_loss(flow_target, fm_pred_coords_without_cond, masks) 

            losses["FM_coords_no_cond"] = fm_coord_loss_without_cond.mean()
            total_loss += losses["FM_coords_no_cond"]

            if self.add_shortcut:
                sc_coord_loss_without_cond = self._coords_loss(shortcut_target, sc_pred_coords_without_cond, masks)
                losses["SC_coords_no_cond"] = sc_coord_loss_without_cond.mean()
                total_loss += losses["SC_coords_no_cond"] * self.sc_loss_weight

        for name, loss_val in losses.items():
            self.log(f"train-{name}", loss_val.mean(), on_step=True, logger=True)

        self.log("train-loss", total_loss.mean(), prog_bar=True, on_step=True, logger=True)

        return total_loss

    def _coords_loss(self, target, predicted,masks):

        n_frames=predicted.shape[1]

        atom_masks=masks.bool().unsqueeze(1).expand(-1,n_frames,-1)

        coord_loss= F.mse_loss(predicted[atom_masks], target[atom_masks],reduction="none")

        return coord_loss 

    def on_train_batch_end(self,output, batch, b_idx):
        if self.ema_gen is not None:
            self.ema_gen.update_parameters(self.trajgen)

    def _generate(self, atomics, redges, pedges, z, masks, rcoords=None, pcoords=None, inference_steps=128, eps=1e-5, with_cond=True):
        time_points = np.linspace(0, 1, inference_steps + 1).tolist()
        dt=1.0/inference_steps
        trajcoords=z.clone().detach()
        B,S,N,_=z.shape

        with torch.no_grad():
            for i in range(inference_steps):
                t = time_points[i]
                time = torch.ones((B,N,1)).to(z)*t
                dt_base = torch.ones_like(time)*math.log2(inference_steps)
                #print ('time',time.shape, 'dt_base', dt_base.shape)
                dt_base=dt_base.long()

                if with_cond:
                    v,f,e = self(
                        atomics, redges, pedges,
                        trajcoords, time, dt_base, masks,
                        rcoords=rcoords, pcoords=pcoords, training=False
                        )
                else:
                    v,f,e = self(
                        atomics, redges, pedges,
                        trajcoords, time, dt_base, masks,
                        rcoords=None, pcoords=None, training=False
                        )
                trajcoords = trajcoords + dt * v

        trajcoords = trajcoords * self.coord_scale

        predicted = {"trajcoords": trajcoords}        
        return predicted

    def validation_step(self, batch, b_idx):

        batch= self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges = batch["radjs"],batch["padjs"]
        noisecoords = batch["noisecoords"]
        masks = batch["masks"]
        rcoords, pcoords = batch["rcoords"], batch["pcoords"]
        #print (noisecoords.shape)
        #print (masks.shape)

        predicted = self._generate(atomics, redges, pedges, noisecoords, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=32, with_cond=True)
        if self.add_noncond_loss:
            predicted_without_cond = self._generate(atomics, redges, pedges, noisecoords, masks, rcoords=None, pcoords=None, inference_steps=32, with_cond=False)
        
        target={"trajcoords": batch["trajcoords"]*self.coord_scale,}
        B,S,N,_=predicted["trajcoords"].shape
        predicted_traj=predicted["trajcoords"].reshape(-1,N,3)
        target_traj=target["trajcoords"].reshape(-1,N,3)
        masks = masks.unsqueeze(1).tile((1,S,1)).reshape(-1,N)
        rmsds = self.conf_rmsd(predicted_traj, target_traj, masks)
        self.eval_metrics["RMSD"].extend(rmsds)

        if self.add_noncond_loss:
            predicted_traj_without_cond=predicted_without_cond["trajcoords"].reshape(-1,N,3)
            rmsds_without_cond = self.conf_rmsd(predicted_traj_without_cond, target_traj, masks)
            self.eval_metrics["RMSD_without_cond"].extend(rmsds_without_cond)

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
        if self.add_noncond_loss:
            rmsd_without_cond=self.eval_metrics["RMSD_without_cond"]
            if len(rmsd_without_cond) == 0:
                rmsd_mean_without_cond, rmsd_median_without_cond, rmsd_std_without_cond = float("inf"), float("inf"), float("inf")
            else:
                rmsd_mean_without_cond, rmsd_median_without_cond, rmsd_std_without_cond = np.mean(rmsd_without_cond), np.median(rmsd_without_cond), np.std(rmsd_without_cond)

        log_metrics = {
            "rmsd_mean": rmsd_mean,
            "rmsd_median": rmsd_median,
            "rmsd_std": rmsd_std,
        }

        if self.add_noncond_loss:
            log_metrics["rmsd_mean_without_cond"] = rmsd_mean_without_cond
            log_metrics["rmsd_median_without_cond"] = rmsd_median_without_cond
            log_metrics["rmsd_std_without_cond"] = rmsd_std_without_cond

        for key, value in log_metrics.items():
            progbar = True if "rmsd_mean" in key else False
            self.log(f"val-{key}", value, on_epoch=True, logger=True, prog_bar=progbar,sync_dist=True)

        if self.add_noncond_loss:
            self.eval_metrics = {"RMSD": [],"RMSD_without_cond":[]}
        else:
            self.eval_metrics = {"RMSD": []}  # Reset metrics for next epoch
    
        return

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()

    def predict_step(self, batch, batch_idx):

        batch= self.flatten_batch(batch)
        atomics = batch["atomics"]
        redges,pedges = batch["radjs"],batch["padjs"]
        noisecoords = batch["noisecoords"]
        masks = batch["masks"]
        rcoords, pcoords = batch["rcoords"], batch["pcoords"]

        predicted = self._generate(atomics, redges, pedges, noisecoords, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=self.default_inference_steps)
        ntraj=predicted["trajcoords"].shape[0]
        
        generated=[]
        for i in range(ntraj):
            natoms=masks[i].sum()
            indices= torch.argmax(atomics[i], dim=-1)[:natoms].cpu().numpy()
            tokens = self.vocab.tokens_from_indices(indices)
            confs = predicted["trajcoords"][i][:,:natoms].cpu().numpy()
            generated.append((natoms,tokens,confs))
        return generated

    def configure_optimizers(self):
        opt = torch.optim.Adam(
            self.trajgen.parameters(),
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