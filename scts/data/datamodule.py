import os
from functools import partial
from pathlib import Path 
import pytorch_lightning as pl
import torch,pickle 
from torch.utils.data import DataLoader
from .rpgraph import RPGraph 
from .rptraj import RPTraj
from .datasets import RPGDataset 
from .trajsets import RPTrajDataset 
from tqdm import tqdm 
from rdkit import Chem

class RPGDataModule(pl.LightningDataModule):
    def __init__(self,
                 vocab,n_bond_types,
                 train_datafile=None,val_datafile=None,test_datafile=None,
                 max_atoms=50,coord_std=1.0,scale_ot=False,equivariant_ot=True,batch_ot=False,
                 scale_ot_factor=0.2, 
                 coord_noise_std=0.2, 
                 batchsize=64,mini_batchsize=4):
        
        super().__init__()
        self.vocab=vocab
        self.n_bond_types=n_bond_types
        self.train_datafile=train_datafile
        self.val_datafile=val_datafile
        self.test_datafile=test_datafile
        self.max_atoms=max_atoms
        self.coord_std=coord_std
        self.scale_ot=scale_ot
        self.equivariant_ot=equivariant_ot
        self.batch_ot=batch_ot
        self.scale_ot_factor=scale_ot_factor
        self.batchsize=batchsize
        self.mini_batchsize=mini_batchsize
        self.coord_noise_std=coord_noise_std 
        self.num_workers=4

    @staticmethod
    def load_rpgs(filepath):
        data_file=filepath.read_bytes()
        datas=pickle.loads(data_file)
        rpgs=[]
        failed_num=0
        for data in tqdm(datas):
            rpgs.append(RPGraph.from_bytes(data))
        return rpgs

    def setup_dataset(self, rpgs=None,mode="train"):

        dataset=RPGDataset( 
                            rpgs = rpgs,
                            vocab = self.vocab,
                            n_bond_types = self.n_bond_types,
                            max_atoms = self.max_atoms,
                            coord_std = self.coord_std,
                            scale_ot=self.scale_ot,
                            equivariant_ot=self.equivariant_ot,
                            scale_ot_factor=self.scale_ot_factor,
                            mini_batch_size=self.mini_batchsize,
                            coord_noise_std=self.coord_noise_std,
                            mode=mode
                        )
        
        return dataset 

    def setup(self,stage=None,train_rpgs=None,val_rpgs=None,test_rpgs=None):
        if stage == "fit" or stage is None:

            if train_rpgs is None:
                assert self.train_datafile.exists(), f"Train data file {self.train_datafile} must be provided when train_mgs is None."
                train_rpgs=self.load_rpgs(self.train_datafile)

            self.trainset=self.setup_dataset(rpgs=train_rpgs,mode="train")

            if val_rpgs is None:
                val_rpgs=self.load_rpgs(self.val_datafile)

            self.valset=self.setup_dataset(rpgs=val_rpgs,mode="test")
            
        if stage == "test" or stage is None:
            if test_rpgs is None:
                test_rpgs = self.load_rpgs(self.test_datafile)

            self.testset=self.setup_dataset(rpgs=test_rpgs,mode="test")

    def create_dataloader(self,dataset,shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batchsize,
            num_workers=self.num_workers,
            shuffle=shuffle,  # Lightning 会自动关闭 shuffle 并用 DistributedSampler
            pin_memory=True,
            drop_last=False,
        ) 
    
    def train_dataloader(self):
        return self.create_dataloader(self.trainset, shuffle=True)
    
    def val_dataloader(self):
        return self.create_dataloader(self.valset)
    
    def test_dataloader(self):
        return self.create_dataloader(self.testset)
    
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # 假设 batch 是一个字典，递归地将所有 tensor 转到 device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
            elif isinstance(v, dict):
                batch[k] = self.transfer_batch_to_device(v, device, dataloader_idx)
            # 如果有 list/tuple 也可以递归处理
        return batch
    
        
class RPTrajDataModule(pl.LightningDataModule):
    def __init__(self,
                 vocab,n_bond_types,
                 train_datafile=None,val_datafile=None,test_datafile=None,
                 max_atoms=50,nframe_in_traj=8,coord_std=1.0,scale_ot=False,equivariant_ot=True,batch_ot=False,
                 scale_ot_factor=0.2, 
                 coord_noise_std=0.2, 
                 batchsize=64,mini_batchsize=4):
        
        super().__init__()
        self.vocab=vocab
        self.n_bond_types=n_bond_types
        self.train_datafile=train_datafile
        self.val_datafile=val_datafile
        self.test_datafile=test_datafile
        self.max_atoms=max_atoms
        self.coord_std=coord_std
        self.scale_ot=scale_ot
        self.equivariant_ot=equivariant_ot
        self.batch_ot=batch_ot
        self.scale_ot_factor=scale_ot_factor
        self.batchsize=batchsize
        self.mini_batchsize=mini_batchsize
        self.coord_noise_std=coord_noise_std 
        self.num_workers=1
        self.nframe_in_traj=nframe_in_traj

    @staticmethod
    def load_rptrajs(filepath):
        data_file=filepath.read_bytes()
        datas=pickle.loads(data_file)
        rptrajs=[]
        failed_num=0
        for data in tqdm(datas):
            rptrajs.append(RPTraj.from_bytes(data))
        return rptrajs

    def setup_dataset(self, rptrajs=None,mode="train"):

        dataset=RPTrajDataset( 
                            rptrajs = rptrajs,
                            vocab = self.vocab,
                            n_bond_types = self.n_bond_types,
                            max_atoms = self.max_atoms,
                            nframe_in_traj = self.nframe_in_traj,
                            coord_std = self.coord_std,
                            scale_ot=self.scale_ot,
                            equivariant_ot=self.equivariant_ot,
                            scale_ot_factor=self.scale_ot_factor,
                            mini_batch_size=self.mini_batchsize,
                            coord_noise_std=self.coord_noise_std,
                            mode=mode
                        )
        
        return dataset 

    def setup(self,stage=None,train_rptrajs=None,val_rptrajs=None,test_rptrajs=None):
        if stage == "fit" or stage is None:

            if train_rptrajs is None:
                assert self.train_datafile.exists(), f"Train data file {self.train_datafile} must be provided when train_rptrajs is None."
                train_rptrajs=self.load_rptrajs(self.train_datafile)

            self.trainset=self.setup_dataset(rptrajs=train_rptrajs,mode="train")
            self.train_loader=self.create_dataloader(self.trainset, shuffle=True,batchsize=self.batchsize)

            if val_rptrajs is None:
                val_rptrajs=self.load_rptrajs(self.val_datafile)

            self.valset=self.setup_dataset(rptrajs=val_rptrajs,mode="test")
            self.val_loader=self.create_dataloader(self.valset,batchsize=16)

        if stage == "test" or stage is None:
            if test_rptrajs is None:
                test_rptrajs = self.load_rptrajs(self.test_datafile)
            
            self.testset=self.setup_dataset(rptrajs=test_rptrajs,mode="test")
            self.test_loader=self.create_dataloader(self.testset,batchsize=16)

    def create_dataloader(self,dataset,shuffle=False,batchsize=1):
        return DataLoader(
            dataset,
            batch_size=batchsize,
            num_workers=self.num_workers,
            shuffle=shuffle,  # Lightning 会自动关闭 shuffle 并用 DistributedSampler
            pin_memory=True,
            drop_last=False,
        ) 
    
    def train_dataloader(self):
        #return self.create_dataloader(self.trainset, shuffle=True)
        return self.train_loader

    def val_dataloader(self):
        #return self.create_dataloader(self.valset)
        return self.val_loader 
    
    def test_dataloader(self):
        #return self.create_dataloader(self.testset)
        return self.test_loader 
    
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # 假设 batch 是一个字典，递归地将所有 tensor 转到 device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
            elif isinstance(v, dict):
                batch[k] = self.transfer_batch_to_device(v, device, dataloader_idx)
            # 如果有 list/tuple 也可以递归处理
        return batch
