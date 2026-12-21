from scts.cli import gpu_count, training_args
from scts.comparm import GP, Update_PARAMS
from scts.models.interface import SCTS_Model

import argparse as arg
import json 
import pickle 
import os 
import pytorch_lightning as L
import torch 
from rdkit import Chem 

parser=arg.ArgumentParser(description='MolGenFlows')
parser.add_argument('--config',type=str,default='ctrl.json')
args = training_args(parser, data_dir="./datasets", extension="rpgs", epochs=1000,
                     checkpoint="../../../models/TSNet_on_RGD1-XTB.ckpt")
jsonfile=args.config
GP=Update_PARAMS(GP,jsonfile)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", GP.CUDA_VISIBLE_DEVICES)
torch.set_float32_matmul_precision("high")
L.seed_everything(12345)

import torch._dynamo
torch._dynamo.config.suppress_errors = True

model=SCTS_Model(  
                  vocab=GP.VOCAB,
                  n_bond_types=GP.N_BOND_TYPES,
                  n_layers=GP.N_LAYERS,
                  coord_std=GP.COORDS_STD_DEV,
                  max_atoms=GP.MAX_ATOMS,
                  max_steps=GP.MAX_STEPS,
                  add_shortcut=True,
                  target="velocity",  # Use "end_point" for T1X
                  with_dispersive_loss=False,
                  add_noncond_loss=True,
               )

model.Train(data_path=args.data_dir,
            epochs=args.epochs,
            lr_schedule="constant",
            save_path=args.save_dir,
            load_ckpt=args.ckpt_path,
            project_name="SCTS_T1X_2p3p4p_finetune",
            val_check_epochs=min(4, args.epochs),
            lr=GP.LR,
            debug=False,
            ngpus=gpu_count(),
            batchsize=GP.BATCH_SIZE,
            )
