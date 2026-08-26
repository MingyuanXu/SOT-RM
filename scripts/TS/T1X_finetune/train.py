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
parser.add_argument('--config',type=str,default='config.json')
args=parser.parse_args()
jsonfile=args.config
GP=Update_PARAMS(GP,jsonfile)

os.environ["CUDA_VISIBLE_DEVICES"]=GP.CUDA_VISIBLE_DEVICES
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

model.Train(data_path='./',
            epochs=1000,
            lr_schedule="constant",
            save_path='./models',                        
            project_name="SCTS_Finetuned_on_T1X_TMC",
            load_ckpt="../../../models/TSNet_on_RGD1-XTB.ckpt",  # Load the pre-trained model checkpoint
            val_check_epochs=4,
            lr=GP.LR,
            debug=False,
            ngpus=4,
            batchsize=GP.BATCH_SIZE,
            )
