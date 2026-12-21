from ..comparm import GP
from ..util.tokeniser import Vocabulary
from pathlib import Path
from functools import partial

from ..util.initlib import disable_lib_stdout,configure_fs
import pytorch_lightning as pl 
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from ..data.datamodule import RPGDataModule,RPTrajDataModule

from .TSGen import EquiInvDynamics, TSGen
from .diff import TS_lightning
from .TrajGen import TrajGen, EquiInvTrajDynamics
from .trajdiff import Traj_lightning

import os 
import numpy as np 
from tqdm import tqdm 
from rdkit import Chem

class SCTS_Model:
    
    def __init__(self,
                    vocab,n_bond_types,coord_std,
                    d_model=384,d_message=128,d_edge=128,d_message_hidden=128,
                    n_layers=12,n_coord_sets=64,n_attn_heads=32,
                    size_emb=8, max_atoms=256,
                    scale_ot=False,batch_ot=False,equivariant_ot=True,
                    loss_weight={"coords":1.0,"bonds":0.2,"energy":0.2,"sc":1.0},
                    max_steps=128,add_shortcut=True,add_noncond_loss=False,self_cond=False,
                    target="velocity",with_dispersive_loss=False
                ):
        
        self.d_model=d_model
        self.d_message=d_message
        self.d_edge=d_edge
        self.d_message_hidden=d_message_hidden
        self.n_layers=n_layers
        self.n_coord_sets=n_coord_sets
        self.n_attn_heads=n_attn_heads
        self.size_emb=size_emb
        self.max_atoms=max_atoms

        self.vocab=vocab
        self.n_atom_feats=self.vocab.size
        self.n_bond_types=n_bond_types
        self.coord_std=coord_std

        self.scale_ot=scale_ot
        self.batch_ot=batch_ot
        self.equivariant_ot=equivariant_ot

        self.loss_weight = loss_weight
        self.add_shortcut = add_shortcut
        self.add_noncond_loss = add_noncond_loss
        self.self_cond = self_cond

        self.max_steps=max_steps
        self.target=target
        self.with_dispersive_loss=with_dispersive_loss

        disable_lib_stdout()
        configure_fs()
        self.__build_network_arch()

        return 
    
    def __build_network_arch(self):
        if self.self_cond:
            in_coord_sets=4
        else:
            in_coord_sets=3

        backbone = EquiInvDynamics(
            d_model=self.d_model,
            d_message=self.d_message,
            d_message_hidden=self.d_message_hidden,
            d_edge=self.d_edge,
            in_coord_sets=in_coord_sets,
            n_coord_sets=self.n_coord_sets,
            n_layers=self.n_layers,
            n_attn_heads=self.n_attn_heads,
            bond_refine=True,
            coord_norm=GP.COORD_NORM,
        )

        self.network = TSGen(
                    d_model=self.d_model,
                    dynamics=backbone,
                    n_atom_feats=self.n_atom_feats,
                    d_edge=self.d_edge,
                    n_edge_types=self.n_bond_types,
                    size_emb=self.size_emb,
                    max_atoms=self.max_atoms,
                    self_cond=self.self_cond
        )

        return

    def create_lightning_module(self,hparams=None,load_ckpt=None):
        
        default_hparams = {
            "coord_loss_weight": self.loss_weight["coords"],
            "edge_loss_weight": self.loss_weight["bonds"],
            "energy_loss_weight": self.loss_weight["energy"],
            "sc_loss_weight": self.loss_weight["sc"],
            "use_ema": True,
            "coord_scale": self.coord_std,
            "lr": 1e-4,
            "add_shortcut": self.add_shortcut,
            "self_cond": self.self_cond,
            "target": self.target,
            "with_dispersive_loss": self.with_dispersive_loss,
            "add_noncond_loss": self.add_noncond_loss,
        }

        if hparams is not None:
            default_hparams.update(hparams)

        if load_ckpt is not None and len(GP.NEW_ATOMS) > 0:
            # ---- Expand checkpoint weights to match current vocab ----
            from ..comparm import expand_atom_weights

            ckpt = torch.load(load_ckpt, map_location="cpu")
            old_state = ckpt["state_dict"]

            default_tokens = GP.SPECIAL_TOKENS + GP.CORE_ATOMS + GP.OTHER_ATOMS
            new_tokens = GP.TOKENS

            # Infer old vocab from checkpoint weight shape
            old_vocab = None
            for k, v in old_state.items():
                if k.endswith("feat_proj.0.weight"):
                    old_vocab = v.shape[1] - self.size_emb - 16
                    break
            old_tokens = list(new_tokens[:old_vocab]) if old_vocab else default_tokens

            expanded_state = expand_atom_weights(
                old_state, default_tokens, new_tokens,
                GP.ATOM_INIT_MAP, size_emb=self.size_emb
            )

            lightning_module = TS_lightning(gen=self.network,
                                            vocab=self.vocab,
                                            **default_hparams)

            # Save random init for unmapped new atoms before loading
            new_atoms = [t for t in new_tokens if t not in old_tokens]
            unmapped = [t for t in new_atoms if t not in GP.ATOM_INIT_MAP]
            saved_random = {}
            if unmapped:
                new_idx = {t: i for i, t in enumerate(new_tokens)}
                gen_w = lightning_module.gen.feat_proj[0].weight.data
                saved_random = {atom: gen_w[:, new_idx[atom]].clone() for atom in unmapped}

            lightning_module.load_state_dict(expanded_state, strict=False)

            # Restore random init for unmapped new atoms
            if unmapped:
                gen_w = lightning_module.gen.feat_proj[0].weight.data
                for atom in unmapped:
                    gen_w[:, new_idx[atom]] = saved_random[atom]
            
        elif load_ckpt is not None:
            lightning_module=TS_lightning.load_from_checkpoint(load_ckpt,
                                                    gen=self.network,map_location="cpu",
                                                    vocab=self.vocab,
                                                    **default_hparams)
            
        else:
            lightning_module = TS_lightning(gen=self.network,
                                                vocab=self.vocab,
                                                **default_hparams)

        return lightning_module
    
    def Train(self,
                data_path,epochs,save_path='./models',project_name="SCTS",
                load_ckpt=None, lr=1e-4,lr_schedule="constant",warm_up_steps=10000,
                acc_batches=1,
                log_steps=50,
                val_check_epochs=2,
                debug=False,
                gradient_clip_val=1.0,
                ngpus=1,
                batchsize=16,
                mini_batchsize=4
            ): 

        self.data_module = RPGDataModule( 
                 self.vocab,self.n_bond_types,
                 train_datafile=Path(data_path)/"train.rpgs",
                 val_datafile=Path(data_path)/"val.rpgs",
                 test_datafile=Path(data_path)/"test.rpgs",
                 max_atoms=self.max_atoms,coord_std=self.coord_std,
                 scale_ot=False,equivariant_ot=True,batch_ot=False,
                 scale_ot_factor=0.2,
                 batchsize=batchsize,mini_batchsize=mini_batchsize,
        )
        
        total_steps_per_epoch=len(RPGDataModule.load_rpgs(Path(data_path)/"train.rpgs"))/batchsize/ngpus/acc_batches

        training_hparams = {
            "lr": lr,
            "lr_schedule": lr_schedule,
            "warm_up_steps": warm_up_steps,
            "total_steps": total_steps_per_epoch,
        }
        
        self.lightning_module=self.create_lightning_module(hparams=training_hparams,load_ckpt=load_ckpt)

        if not debug:
            os.makedirs("./TensorBoard", exist_ok=True)
            logger = TensorBoardLogger(f"./TensorBoard", name=project_name, version=None)
        else:
            logger = None 

        lr_monitor = LearningRateMonitor(logging_interval="step")

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        #checkpointing = ModelCheckpoint(dirpath=save_path,save_top_k=3,every_n_epochs=1, monitor="val-rmsd_median", mode="min", save_last=True)
        checkpoint_mean = ModelCheckpoint(
            dirpath=save_path,
            filename='mean-{epoch:02d}-val-rmsd_mean-{val-rmsd_mean:.4f}',
            save_top_k=2,
            every_n_epochs=1,
            monitor="val-rmsd_mean",
            mode="min",
            save_last=True,
        )

        checkpoint_median = ModelCheckpoint(
            dirpath=save_path,
            filename='median-{epoch:02d}-val-rmsd_median-{val-rmsd_median:.4f}',
            save_top_k=2,
            every_n_epochs=1,
            monitor="val-rmsd_median",
            mode="min",
            save_last=True,
        )
        trainer = pl.Trainer(
            devices=ngpus,
            min_epochs=epochs,
            max_epochs=epochs,
            logger=logger,
            log_every_n_steps=log_steps,
            accumulate_grad_batches=acc_batches,
            gradient_clip_val=gradient_clip_val,
            check_val_every_n_epoch=val_check_epochs,
            callbacks=[lr_monitor, checkpoint_mean,checkpoint_median],
            precision="32",
            strategy="ddp_find_unused_parameters_true",
        )

        trainer.fit(self.lightning_module, self.data_module)
        return
    
    def record_ts_to_xyz(self,generations,savefile):
        with open(savefile, 'w') as f:
            for tup in generations:
                natoms,atomics,coords,E_a=tup
                f.write(f"{natoms}\n")
                f.write(f"E_a: {E_a:.3f}\n")
                for i in range(natoms):
                    atomic_num = atomics[i]
                    coord = coords[i]
                    f.write(f"{atomic_num} {coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f}\n")
        return
    
    def Sample(self,rpg,
                save_path='./samples',
                inference_steps=128,
                n_samples=1000,            
                load_ckpt=None,
                with_rp_coords=True, 
                batchsize=4,mini_batchsize=4, has_reference=True):
        
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)
        
        self.data_module = RPGDataModule(
            self.vocab, self.n_bond_types,
            max_atoms=self.max_atoms, coord_std=self.coord_std,
            scale_ot=False, equivariant_ot=True, batch_ot=False,
            scale_ot_factor=0.2,
            batchsize=batchsize, mini_batchsize=mini_batchsize
        )

        self.data_module.setup(stage="test",test_rpgs = [rpg]*n_samples)

        self.lightning_module=self.create_lightning_module(
            hparams=None,
            load_ckpt=load_ckpt,
        )
        natoms= rpg.natoms
        indices=torch.argmax(rpg.atomics, dim=-1).cpu().numpy()
        indices = [int(idx) for idx in indices]
        atomics = self.vocab.tokens_from_indices(indices)

        rcoords= rpg.rcoords.numpy()
        pcoords= rpg.pcoords.numpy()
        tscoords = rpg.tscoords.numpy()
        self.record_ts_to_xyz([(natoms, atomics, rcoords, 0.0)], savefile=f"{save_path}/{rpg.rxnid}_r.xyz")
        self.record_ts_to_xyz([(natoms, atomics, pcoords, 0.0)], savefile=f"{save_path}/{rpg.rxnid}_p.xyz")
        if has_reference:
            self.record_ts_to_xyz([(natoms, atomics, tscoords, 0.0)], savefile=f"{save_path}/{rpg.rxnid}_ref.xyz")

        outputs=[]
        test_dl= self.data_module.test_dataloader()
        self.lightning_module.eval()
        cuda_model= self.lightning_module.to("cuda")
        rmsds=[]
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dl):
                batch= cuda_model.flatten_batch(batch)
                atomics = batch["atomics"].cuda()
                redges,pedges = batch["radjs"].cuda(),batch["padjs"].cuda()
                noise = batch["noise"].cuda()
                masks = batch["masks"].cuda()
                rcoords, pcoords = batch["rcoords"].cuda(), batch["pcoords"].cuda()
                tscoords= batch["tscoords"].cuda()*self.coord_std if "tscoords" in batch else None
                if with_rp_coords:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=inference_steps)
                else:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=None, pcoords=None, inference_steps=inference_steps)
                nts=predicted["tscoords"].shape[0]

                if has_reference:
                    rmsd=cuda_model.conf_rmsd(predicted["tscoords"], tscoords, masks)
                    rmsds+=rmsd
                generations=[]
                for i in range(nts):
                    natoms=masks[i].sum()
                    indices= torch.argmax(atomics[i], dim=-1)[:natoms].cpu().numpy()
                    #print (indices,type(indices[0]))
                    indices=[int(idx) for idx in indices]
                    tokens = self.vocab.tokens_from_indices(indices)
                    conf = predicted["tscoords"][i][:natoms].cpu().numpy()
                    E_a = 0 
                    
                    generations.append((natoms,tokens,conf,E_a))
                    
                outputs+=generations
        rmsd_mean=np.mean(rmsds) if has_reference else None
        rmsd_min=np.min(rmsds) if has_reference else None

        savefile= Path(save_path)/f"{rpg.rxnid}_ts.xyz"
        self.record_ts_to_xyz(outputs, savefile)
        return rmsd_mean, rmsd_min

    def Eval(self,rpgs,
                inference_steps=128,
                n_samples=1000,            
                load_ckpt=None,
                with_rp_coords=True, 
                batchsize=4,mini_batchsize=4):
        
        self.data_module = RPGDataModule(
            self.vocab, self.n_bond_types,
            max_atoms=self.max_atoms, coord_std=self.coord_std,
            scale_ot=False, equivariant_ot=True, batch_ot=False,
            scale_ot_factor=0.2,
            batchsize=batchsize, mini_batchsize=mini_batchsize
        )

        self.data_module.setup(stage="test",test_rpgs = rpgs)

        self.lightning_module=self.create_lightning_module(
            hparams=None,
            load_ckpt=load_ckpt,
        )

        test_dl= self.data_module.test_dataloader()
        self.lightning_module.eval()
        cuda_model= self.lightning_module.to("cuda")
        rmsds=[]
        from time import time
        start_time=time()

        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(test_dl)):
                batch= cuda_model.flatten_batch(batch)
                atomics = batch["atomics"].cuda()
                redges,pedges = batch["radjs"].cuda(),batch["padjs"].cuda()
                noise = batch["noise"].cuda()
                masks = batch["masks"].cuda()
                rcoords, pcoords = batch["rcoords"].cuda(), batch["pcoords"].cuda()
                tscoords= batch["tscoords"].cuda()*self.coord_std if "tscoords" in batch else None
                if with_rp_coords:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=inference_steps)
                else:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=None, pcoords=None, inference_steps=inference_steps)
                nts=predicted["tscoords"].shape[0]

                rmsd=cuda_model.conf_rmsd(predicted["tscoords"], tscoords, masks)
                rmsds+=rmsd

        rmsd_mean=np.mean(rmsds)
        rmsd_median=np.median(rmsds)
        end_time=time()
        total_time = end_time-start_time
        print (f"Mean RMSD: {rmsd_mean:.3f} Angstrom, Median RMSD: {rmsd_median:.3f} Angstrom, Time(s)/reactions :{total_time/len(rmsds):.3f}")
        return rmsd_mean, rmsd_median, total_time

class SCPath_Model:
    def __init__(self,
                    vocab,n_bond_types,coord_std,
                    d_model=384,d_message=128,d_edge=128,d_message_hidden=128,
                    n_layers=12, n_hidden_sets=64, n_attn_heads=32,
                    size_emb=8, max_atoms=256,
                    scale_ot=False,batch_ot=False,equivariant_ot=True,
                    loss_weight={"coords":1.0,"sc":1.0},
                    max_steps=128,add_shortcut=True,add_noncond_loss=False, n_frames=8
                ):
        
        self.d_model=d_model
        self.d_message=d_message
        self.d_edge=d_edge
        self.d_message_hidden=d_message_hidden
        self.n_layers=n_layers
        self.n_hidden_sets=n_hidden_sets
        self.n_attn_heads=n_attn_heads
        self.size_emb=size_emb
        self.max_atoms=max_atoms

        self.vocab=vocab
        self.n_atom_feats=self.vocab.size
        self.n_bond_types=n_bond_types
        self.coord_std=coord_std

        self.scale_ot=scale_ot
        self.batch_ot=batch_ot
        self.equivariant_ot=equivariant_ot

        self.loss_weight=loss_weight
        self.add_shortcut=add_shortcut
        self.add_noncond_loss=add_noncond_loss
        self.max_steps=max_steps
        self.n_frames = n_frames
        disable_lib_stdout()
        configure_fs()
        self.__build_network_arch()

        return 
    
    def __build_network_arch(self):
        backbone = EquiInvTrajDynamics(
            d_model=self.d_model,
            d_message=self.d_message,
            d_edge=self.d_edge,
            n_hidden_sets=self.n_hidden_sets,
            n_layers=self.n_layers,
            in_sets=self.n_frames+2,
            out_sets=self.n_frames,
            n_attn_heads=self.n_attn_heads,
            d_message_hidden=self.d_message_hidden,
            coord_norm=GP.COORD_NORM,
            eps=1e-6
        )

        self.network = TrajGen(
                    d_model=self.d_model,
                    trajdynamics=backbone,
                    n_atom_feats=self.n_atom_feats,
                    d_edge=self.d_edge,
                    n_edge_types=self.n_bond_types,
                    size_emb=self.size_emb,
                    max_atoms=self.max_atoms,
                    n_frames=self.n_frames
        )

        return

    def create_lightning_module(self,hparams=None,load_ckpt=None):
        
        default_hparams = {
            "coord_loss_weight": self.loss_weight["coords"],
            "sc_loss_weight": self.loss_weight["sc"],
            "use_ema": True,
            "coord_scale": self.coord_std,
            "lr": 1e-4,
            "add_shortcut": self.add_shortcut,
            "add_noncond_loss": self.add_noncond_loss,
        }

        if hparams is not None:
            default_hparams.update(hparams)

        if load_ckpt is not None and len(GP.NEW_ATOMS) > 0:
            # ---- Expand checkpoint weights to match current vocab ----
            from ..comparm import expand_atom_weights

            ckpt = torch.load(load_ckpt, map_location="cpu")
            old_state = ckpt["state_dict"]

            default_tokens = GP.SPECIAL_TOKENS + GP.CORE_ATOMS + GP.OTHER_ATOMS
            new_tokens = GP.TOKENS

            old_vocab = None
            for k, v in old_state.items():
                if k.endswith("feat_proj.0.weight"):
                    old_vocab = v.shape[1] - self.size_emb - 16
                    break
            old_tokens = list(new_tokens[:old_vocab]) if old_vocab else default_tokens

            expanded_state = expand_atom_weights(
                old_state, default_tokens, new_tokens,
                GP.ATOM_INIT_MAP, size_emb=self.size_emb
            )

            lightning_module = Traj_lightning(trajgen=self.network,
                                              vocab=self.vocab,
                                              **default_hparams)

            # Save random init for unmapped new atoms before loading
            new_atoms = [t for t in new_tokens if t not in old_tokens]
            unmapped = [t for t in new_atoms if t not in GP.ATOM_INIT_MAP]
            saved_random = {}
            if unmapped:
                new_idx = {t: i for i, t in enumerate(new_tokens)}
                gen_w = lightning_module.trajgen.feat_proj[0].weight.data
                saved_random = {atom: gen_w[:, new_idx[atom]].clone() for atom in unmapped}

            lightning_module.load_state_dict(expanded_state, strict=False)

            # Restore random init for unmapped new atoms
            if unmapped:
                gen_w = lightning_module.trajgen.feat_proj[0].weight.data
                for atom in unmapped:
                    gen_w[:, new_idx[atom]] = saved_random[atom]

        elif load_ckpt is not None:
            lightning_module=Traj_lightning.load_from_checkpoint(load_ckpt,
                                                    trajgen=self.network,
                                                    vocab=self.vocab,map_location="cpu",
                                                    **default_hparams)

        else:
            lightning_module = Traj_lightning(trajgen=self.network,
                                                vocab=self.vocab,
                                                **default_hparams)

        return lightning_module
    
    def Train(self,
                data_path,epochs,save_path='./models',project_name="SCPath",
                load_ckpt=None, lr=1e-4, lr_schedule="constant", warm_up_steps=10000,
                acc_batches=1,
                log_steps=50,
                val_check_epochs=1,
                debug=False,
                gradient_clip_val=1.0,
                ngpus=1,
                batchsize=16,
                mini_batchsize=3
            ): 

        self.data_module = RPTrajDataModule( 
                 self.vocab,self.n_bond_types,
                 train_datafile=Path(data_path)/"train.rptrajs",
                 val_datafile=Path(data_path)/"val.rptrajs",
                 test_datafile=Path(data_path)/"test.rptrajs",
                 max_atoms=self.max_atoms,coord_std=self.coord_std,
                 scale_ot=False,equivariant_ot=True,batch_ot=False,
                 scale_ot_factor=0.2,nframe_in_traj=self.n_frames,
                 batchsize=batchsize,mini_batchsize=mini_batchsize,
        )

        total_steps_per_epoch=len(RPTrajDataModule.load_rptrajs(Path(data_path)/"train.rptrajs"))/batchsize/ngpus/acc_batches

        training_hparams = {
            "lr": lr,
            "lr_schedule": lr_schedule,
            "warm_up_steps": warm_up_steps,
            "total_steps": total_steps_per_epoch,
        }
        
        self.lightning_module=self.create_lightning_module(hparams=training_hparams,load_ckpt=load_ckpt)

        if not debug:
            os.makedirs("./TensorBoard", exist_ok=True)
            logger = TensorBoardLogger(f"./TensorBoard", name=project_name, version=None)
        else:
            logger = None 

        lr_monitor = LearningRateMonitor(logging_interval="step")

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        #checkpointing = ModelCheckpoint(dirpath=save_path,save_top_k=3,every_n_epochs=1, monitor="val-rmsd_mean", mode="min", save_last=True)
        checkpoint_mean = ModelCheckpoint(
            dirpath=save_path,
            filename='mean-{epoch:02d}-val-rmsd_mean-{val-rmsd_mean:.4f}',
            save_top_k=2,
            every_n_epochs=1,
            monitor="val-rmsd_mean",
            mode="min",
            save_last=True,
        )

        checkpoint_median = ModelCheckpoint(
            dirpath=save_path,
            filename='median-{epoch:02d}-val-rmsd_median-{val-rmsd_median:.4f}',
            save_top_k=2,
            every_n_epochs=1,
            monitor="val-rmsd_median",
            mode="min",
            save_last=True,
        )

        trainer = pl.Trainer(
            devices=ngpus,
            min_epochs=epochs,
            max_epochs=epochs,
            logger=logger,
            log_every_n_steps=log_steps,
            accumulate_grad_batches=acc_batches,
            gradient_clip_val=gradient_clip_val,
            check_val_every_n_epoch=val_check_epochs,
            #val_check_interval=0.1,
            callbacks=[lr_monitor, checkpoint_mean, checkpoint_median],
            precision="32",
            strategy="ddp_find_unused_parameters_true",
        )

        trainer.fit(self.lightning_module, self.data_module)
        return
    
    def record_struct_to_xyz(self,generations,savefile):
        with open(savefile, 'w') as f:
            for tup in generations:
                natoms,atomics,coords=tup
                f.write(f"{natoms}\n")
                f.write("\n")
                for i in range(natoms):
                    atomic_num = atomics[i]
                    coord = coords[i]
                    f.write(f"{atomic_num} {coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f}\n")
        return

    def record_trajs_to_xyz(self,generations,savefile):
        with open(savefile, 'w') as f:
            for tup in generations:
                natoms,atomics,trajcoords=tup
                #print (trajcoords.shape)
                n_frames = trajcoords.shape[0]
                for j in range(n_frames):
                    f.write(f"{natoms}\n")
                    f.write("\n")
                    for i in range(natoms):
                        atomic_num = atomics[i]
                        coord = trajcoords[j][i]
                        f.write(f"{atomic_num} {coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f}\n")
        return
    
    def Sample(self,rptraj,
                save_path='./samples',
                inference_steps=128,
                n_samples=4,            
                load_ckpt=None, 
                with_rp_coords=True,
                batchsize=4,mini_batchsize=4, has_reference=True):
        
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)
        
        self.data_module = RPTrajDataModule(
            self.vocab, self.n_bond_types,
            max_atoms=self.max_atoms, coord_std=self.coord_std,
            scale_ot=False, equivariant_ot=True, batch_ot=False,
            scale_ot_factor=0.2,nframe_in_traj=self.n_frames,
            batchsize=batchsize, mini_batchsize=mini_batchsize,
        )

        self.data_module.setup(stage="test",test_rptrajs = [rptraj]*n_samples)

        self.lightning_module=self.create_lightning_module(
            hparams=None,
            load_ckpt=load_ckpt,
        )

        natoms= rptraj.natoms
        indices=torch.argmax(rptraj.atomics, dim=-1).cpu().numpy()
        indices = [int(idx) for idx in indices]
        atomics = self.vocab.tokens_from_indices(indices)

        rcoords= rptraj.rcoords.numpy()
        pcoords= rptraj.pcoords.numpy()
        trajcoords = rptraj.trajcoords.numpy()
        self.record_struct_to_xyz([(natoms, atomics, rcoords)], savefile=f"{save_path}/{rptraj.rxnid}_r.xyz")
        self.record_struct_to_xyz([(natoms, atomics, pcoords)], savefile=f"{save_path}/{rptraj.rxnid}_p.xyz")
        if has_reference:
            self.record_trajs_to_xyz([(natoms, atomics, trajcoords)], savefile=f"{save_path}/{rptraj.rxnid}_reftraj.xyz")

        outputs=[]
        test_dl= self.data_module.test_dataloader()
        self.lightning_module.eval()
        cuda_model= self.lightning_module.to("cuda")
        rmsds=[]
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dl):
                
                batch= cuda_model.flatten_batch(batch)
                atomics = batch["atomics"].cuda()
                redges,pedges = batch["radjs"].cuda(),batch["padjs"].cuda()
                noise = batch["noisecoords"].cuda()
                masks = batch["masks"].cuda()
                rcoords, pcoords = batch["rcoords"].cuda(), batch["pcoords"].cuda()
                trajcoords= batch["trajcoords"].cuda()*self.coord_std if "trajcoords" in batch else None
                
                if with_rp_coords:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=inference_steps,with_cond=True)
                else:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=None, pcoords=None, inference_steps=inference_steps,with_cond=False)
                nts=predicted["trajcoords"].shape[0]
                
                if has_reference:
                    target={"trajcoords": batch["trajcoords"]*self.coord_std,}
                    B,S,N,_=predicted["trajcoords"].shape
                    predicted_traj=predicted["trajcoords"].reshape(-1,N,3).cuda()
                    target_traj=target["trajcoords"].reshape(-1,N,3).cuda()

                    frame_masks = masks.unsqueeze(1).tile((1,S,1)).reshape(-1,N).cuda()
                    rmsd = cuda_model.conf_rmsd(predicted_traj, target_traj, frame_masks)
                    rmsds+=rmsd
                generations=[]
                for i in range(nts):
                    natoms=masks[i].sum()
                    indices= torch.argmax(atomics[i], dim=-1)[:natoms].cpu().numpy()
                    #print (indices,type(indices[0]))
                    indices=[int(idx) for idx in indices]
                    tokens = self.vocab.tokens_from_indices(indices)
                    conf = predicted["trajcoords"][i][:,:natoms].cpu().numpy()
                    
                    generations.append((natoms,tokens,conf))
                    
                outputs+=generations
        
        rmsd_mean=np.mean(rmsds) if has_reference else None

        if has_reference:
            print(f"{rptraj.rxnid} Mean RMSD Considering Chirality: {rmsd_mean:.3f} Angstrom")
        savefile= Path(save_path)/f"{rptraj.rxnid}_traj.xyz"
        self.record_trajs_to_xyz(outputs, savefile)
        return rmsd_mean
    
    def Eval(self,rptrajs,
                inference_steps=128,
                load_ckpt=None, 
                with_rp_coords=True,
                batchsize=4,mini_batchsize=4):
        
        self.data_module = RPTrajDataModule(
            self.vocab, self.n_bond_types,
            max_atoms=self.max_atoms, coord_std=self.coord_std,
            scale_ot=False, equivariant_ot=True, batch_ot=False,
            scale_ot_factor=0.2,nframe_in_traj=self.n_frames,
            batchsize=batchsize, mini_batchsize=mini_batchsize,
        )

        self.data_module.setup(stage="test",test_rptrajs = rptrajs)

        self.lightning_module=self.create_lightning_module(
            hparams=None,
            load_ckpt=load_ckpt,
        )

        test_dl= self.data_module.test_dataloader()
        self.lightning_module.eval()
        cuda_model= self.lightning_module.to("cuda")
        rmsds=[]
        from time import time 
        start_time=time()
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(test_dl)):
                
                batch= cuda_model.flatten_batch(batch)
                atomics = batch["atomics"].cuda()
                redges,pedges = batch["radjs"].cuda(),batch["padjs"].cuda()
                noise = batch["noisecoords"].cuda()
                masks = batch["masks"].cuda()
                rcoords, pcoords = batch["rcoords"].cuda(), batch["pcoords"].cuda()
                trajcoords= batch["trajcoords"].cuda()*self.coord_std if "trajcoords" in batch else None
                #print (trajcoords.shape)
                if with_rp_coords:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=rcoords, pcoords=pcoords, inference_steps=inference_steps,with_cond=True)
                else:
                    predicted = cuda_model._generate(atomics, redges, pedges, noise, masks, rcoords=None, pcoords=None, inference_steps=inference_steps,with_cond=False)
                nts=predicted["trajcoords"].shape[0]
                #print ('nts',nts)
                target={"trajcoords": batch["trajcoords"]*self.coord_std,}
                B,S,N,_=predicted["trajcoords"].shape
                predicted_traj=predicted["trajcoords"].reshape(-1,N,3).cuda()
                target_traj=target["trajcoords"].reshape(-1,N,3).cuda()
                #print ('target_traj.shape',target_traj.shape)
                #print ('predicted_traj.shape',predicted_traj.shape)
                masks = masks.unsqueeze(1).tile((1,S,1)).reshape(-1,N).cuda()
                rmsd = cuda_model.conf_rmsd(predicted_traj, target_traj, masks)
                rmsds+=rmsd
                
        rmsd_mean=np.mean(rmsds)
        end_time=time()
        total_time = end_time-start_time
        print(f"Mean RMSD considering Chirality: {rmsd_mean:.3f} Angstrom, Time(s)/reactions: {(end_time-start_time)/len(rptrajs):.1f} s")
        return rmsd_mean, total_time 
    

    
    