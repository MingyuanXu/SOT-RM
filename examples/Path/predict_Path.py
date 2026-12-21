from scts.cli import parse_bool
from scts.models.interface import SCPath_Model
from scts.data.datamodule import RPTrajDataModule
from scts.comparm import GP,Update_PARAMS
import pickle 
import os
from pathlib import Path 
import logging 
from scts.util.initlib import create_RPTraj_for_prediction

from tqdm import tqdm 

import argparse as arg

parser = arg.ArgumentParser(description="SOT-RM Path Sampling")
parser.add_argument('-i','--input', default='ctrl_sample.json')
parser.add_argument('-r','--rxyz',type=str,default='reactant.xyz')
parser.add_argument('-p','--pxyz',type=str,default='product.xyz')
parser.add_argument('--inference_steps', type=int, default=128, choices=[1,2,4,8,16,32,64,128],)
parser.add_argument('--n_samples', type=int, default=4,)
parser.add_argument('--ckpt_path', type=str, default='../../models/SOT-RM_PathNet.ckpt',)
parser.add_argument('--save_dir', type=str, default='./samples/',)
parser.add_argument('--with_rp_coords', type=parse_bool, default=True,)
parser.add_argument('--rxnid', type=str, default='test',)

args=parser.parse_args()
jsonfile=args.input

GP=Update_PARAMS(GP,jsonfile)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", GP.CUDA_VISIBLE_DEVICES)
os.environ["CUDA_LAUNCH_BLOCKING"]="0"

model=SCPath_Model(
    vocab=GP.VOCAB,
    n_bond_types=GP.N_BOND_TYPES,
    coord_std=GP.COORDS_STD_DEV,
    n_layers=GP.N_LAYERS,
    n_frames=GP.N_FRAMES,
    add_shortcut=True,
    add_noncond_loss=True,
    d_model=128,
    d_message=64,
    n_hidden_sets=32,
    n_attn_heads=8,
    d_edge=32,
)

rptraj=create_RPTraj_for_prediction(args.rxyz,args.pxyz,rxnid=args.rxnid)

model.Sample(rptraj=rptraj,
                        save_path=args.save_dir,
                        has_reference=False, 
                        inference_steps=args.inference_steps,
                        n_samples=args.n_samples,
                        load_ckpt=args.ckpt_path,
                        with_rp_coords=args.with_rp_coords,
                        batchsize=1,mini_batchsize=1)
