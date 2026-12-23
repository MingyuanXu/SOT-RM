from scts.cli import parse_bool
from scts.comparm import GP, Update_PARAMS
from scts.models.interface import SCTS_Model

from scts.util.rmsd import mass_weighted_kabsch_align
from scts.util.initlib import create_RPGraph_for_prediction
from scts.comparm import GP
from scts.util.rdkit import PT 
import argparse as arg
import json 
import pickle 
import os 
import pytorch_lightning as L
import torch 
from rdkit import Chem 
from pathlib import Path
from tqdm import tqdm
import numpy as np 

parser=arg.ArgumentParser(description='MolGenFlows')
parser.add_argument('-c','--config',type=str,default='ctrl_sample.json')
parser.add_argument('-r','--rxyz',type=str,default='reactant.xyz')
parser.add_argument('-p','--pxyz',type=str,default='product.xyz')
parser.add_argument('--ckpt_path', type=str, default='../../models/SOT-RM_TSNet.ckpt', )
parser.add_argument('--save_dir', type=str, default='./samples/', )
parser.add_argument('--inference_steps', type=int, default=128, choices=[1,2,4,8,16,32,64,128], )
parser.add_argument('--n_samples', type=int, default=1, )
parser.add_argument(
    '--with_rp_coords', type=parse_bool, default=True,
    help='Condition TSNet on aligned reactant and product 3D coordinates (default: True).'
)
parser.add_argument('--rxnid', type=str, default='test', )

args=parser.parse_args()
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
                  with_dispersive_loss=False
                )

rpg=create_RPGraph_for_prediction(args.rxyz,args.pxyz,rxnid=args.rxnid)

model.Sample(rpg,
        save_path=args.save_dir,
        has_reference=False,
        inference_steps=args.inference_steps,                        
        n_samples=args.n_samples,
        load_ckpt=args.ckpt_path,
        with_rp_coords=args.with_rp_coords,
        batchsize=1,
        mini_batchsize=1
        )
