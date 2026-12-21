from ase.io import read
from pathlib import Path
import numpy as np 
from scts.util.rmsd import read_xyz_frames_advanced,kabsch_rmsd,dmae 
from tqdm import tqdm 
from scts.util.pymatgen_rmsd import *
from pymatgen.core import Molecule
from scts.data.datamodule import RPGDataModule
import argparse
from scts.comparm import GP

parser = argparse.ArgumentParser(description="SOT-RM TS RMSD evaluation")

parser.add_argument('--test_rptrajs_path', type=str, default='../../datasets/TS/t1x_test.rpgs', )
parser.add_argument('--dir', type=str, default='./T1X_finetune/samples/', )
parser.add_argument('--output', type=str, default='./rmsd_summary.csv', )

args = parser.parse_args()
if not Path(args.dir).is_dir():
    parser.error(f"Missing samples directory {args.dir}. Run sample.py first and check --dir.")
output_csv = Path(args.output)
output_csv.parent.mkdir(parents=True, exist_ok=True)

GP.update()

logfile = output_csv.open("w")
logfile.write("RXNID, Mean RMSD, Min RMSD\n")
rpgs=RPGDataModule.load_rpgs(Path(args.test_rptrajs_path))
mean_rmsds=[]
min_rmsds=[]
for idx, rpg in enumerate(rpgs):
    xyzname=f"{args.dir}/{idx}/{rpg.rxnid}_ts.xyz"
    frames=read_xyz_frames_advanced(xyzname)
    xyzs=np.array([frame["coordinates"] for frame in frames])
    genmols=[Molecule(frames[i]["atoms"], frames[i]["coordinates"]) for i in range(len(frames))]
    refframes=read_xyz_frames_advanced(xyzname[:-6]+"ref.xyz")
    refmol=Molecule(refframes[0]["atoms"], refframes[0]["coordinates"])

    refxyzs=np.array([frame["coordinates"] for frame in refframes])[0]
    rmsds=np.array([
        pymatgen_rmsd(refmol,genmols[i],ignore_chirality=True) for i in range(len(genmols))
    ])

    mean_rmsd=np.mean(rmsds)
    min_rmsd=np.min(rmsds)


    mean_rmsds.append(mean_rmsd)
    min_rmsds.append(min_rmsd)

    logfile.write(f"{rpg.rxnid},{mean_rmsd:.4f}, {min_rmsd:.4f}\n")
    logfile.flush()
          
logfile.close()
print(f"Summary written to {output_csv}")
print ("Mean RMSD:", np.mean(mean_rmsds))
print ("Median RMSD:", np.median(mean_rmsds))
