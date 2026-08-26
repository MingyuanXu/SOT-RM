from scts.models.interface import SCPath_Model
from scts.comparm import GP,Update_PARAMS
import pickle 
import os
from pathlib import Path 
import logging 

from tqdm import tqdm 

import argparse as arg
parser = arg.ArgumentParser(description="SCPath")
parser.add_argument('-i','--input')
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

data_path=Path("./datasets")

model.Train(data_path=data_path,
            epochs=1000, 
            save_path="./models", 
            load_ckpt="../../../models/PathNet_on_RGD1-XTB.ckpt",
            project_name="SCPath_on_halo8_finetune", 
            lr=GP.LR, 
            ngpus=2, 
            batchsize=GP.BATCH_SIZE,
            mini_batchsize=2,
            lr_schedule="constant"
            )

