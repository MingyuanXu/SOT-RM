from scts.models.interface import SCPath_Model
from scts.data.datamodule import RPTrajDataModule
from scts.comparm import GP,Update_PARAMS
import pickle 
import os
from pathlib import Path 
import logging 

from tqdm import tqdm 

import argparse as arg

parser = arg.ArgumentParser(description="SOT-RM Path Sampling")
parser.add_argument('-i','--input', default='ctrl_sample.json')
parser.add_argument('--test_rptrajs_path', type=str, default='../../../datasets/Path/RGD1-XTB_test.rptrajs', )
parser.add_argument('--inference_steps', type=int, default=128, choices=[1,2,4,8,16,32,64,128], )
parser.add_argument('--n_samples', type=int, default=4, )
parser.add_argument('--ckpt_path', type=str, default='./PathNet_on_RGD1-XTB.ckpt', )
parser.add_argument('--save_dir', type=str, default='./samples_with_rp/', )
parser.add_argument('--with_rp_coords', type=bool, default=True, )

args=parser.parse_args()
jsonfile=args.input

GP=Update_PARAMS(GP,jsonfile)
os.environ["CUDA_VISIBLE_DEVICES"]=GP.CUDA_VISIBLE_DEVICES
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

test_rptrajs=RPTrajDataModule.load_rptrajs(Path(args.test_rptrajs_path))
print (len(test_rptrajs))

for did,data in enumerate(test_rptrajs):
    rmsd_mean =model.Sample(rptraj=data,
                                    save_path=f"./samples_{args.inference_steps}_{args.with_rp_coords}/{did}", 
                                    inference_steps=args.inference_steps,
                                    n_samples=args.n_samples,
                                    load_ckpt=args.ckpt_path,
                                    with_rp_coords=args.with_rp_coords,
                                    batchsize=1,
                                    mini_batchsize=4)

