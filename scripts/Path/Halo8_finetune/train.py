from scts.cli import gpu_count, training_args
from scts.models.interface import SCPath_Model
from scts.comparm import GP,Update_PARAMS
import pickle 
import os
from pathlib import Path 
import logging 

from tqdm import tqdm 

import argparse as arg
parser = arg.ArgumentParser(description="SCPath")
parser.add_argument('-i','--input', default='ctrl.json')
args = training_args(parser, data_dir="./datasets", extension="rptrajs", epochs=1000,
                     checkpoint="../../../models/PathNet_on_RGD1-XTB.ckpt")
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

model.Train(data_path=args.data_dir,
            epochs=args.epochs, 
            save_path=args.save_dir,
            load_ckpt=args.ckpt_path,
            project_name="SCPath_on_halo8_finetune", 
            lr=GP.LR, 
            ngpus=gpu_count(),
            batchsize=GP.BATCH_SIZE,
            mini_batchsize=2,
            lr_schedule="constant"
            )

