from scts.cli import parse_bool
from scts.comparm import GP, Update_PARAMS
from scts.models.interface import SCTS_Model
from scts.data.datamodule import RPGDataModule  
import argparse as arg
import json 
import pickle 
import os 
import pytorch_lightning as L
import torch 
from rdkit import Chem 
from pathlib import Path
from scts.data.rpgraph import RPGraph
from tqdm import tqdm
parser = arg.ArgumentParser(description="SOT-RM TS Sampling")
parser.add_argument('-i','--input', default='ctrl_sample.json')
parser.add_argument('--test_rpgs_path', '--test_rptrajs_path', type=str, default='../../../datasets/TS/T1X_2p3p4p.rpgs', )
parser.add_argument('--inference_steps', type=int, default=128, choices=[1,2,4,8,16,32,64,128], )
parser.add_argument('--n_samples', type=int, default=4, )
parser.add_argument('--ckpt_path', type=str, default='../../../models/TSNet_on_T1X_2p3p4p.ckpt', )
parser.add_argument('--save_dir', type=str, default='./samples/', )
parser.add_argument('--with_rp_coords', type=parse_bool, default=True, )
args=parser.parse_args()
jsonfile=args.input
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

rpgs=RPGDataModule.load_rpgs(Path(args.test_rpgs_path))

with open(f"TS_Sample_results_{args.inference_steps}_{args.with_rp_coords}.txt", "w") as f:
    f.write("rxnid\tmean_rmsd\tmin_rmsd\n")
    for i,rpg in tqdm(enumerate(rpgs)):
        rmsd_mean,rmsd_min=model.Sample(rpg,
            save_path=f'{args.save_dir}/{i}',
            inference_steps=args.inference_steps,                        
            n_samples=args.n_samples,
            load_ckpt=args.ckpt_path,
            with_rp_coords=args.with_rp_coords,
            batchsize=1,
            )
        f.write(f"{rpg.rxnid}\t{rmsd_mean:.3f}\t{rmsd_min:.3f}\n")
        f.flush()
