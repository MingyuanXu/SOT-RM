
from ase.io import read
from pathlib import Path
import numpy as np 
from scts.util.rmsd import read_xyz_frames_advanced,kabsch_rmsd,dmae 
from tqdm import tqdm 
from scts.util.pymatgen_rmsd import *
from pymatgen.core import Molecule
from multiprocessing import Pool, cpu_count
import csv
import os
import argparse
from scts.comparm import GP 
from scts.data.datamodule import RPTrajDataModule

parser = argparse.ArgumentParser(description="SOT-RM Path RMSD evaluation")

parser.add_argument('--test_rptrajs_path', type=str, default='../../datasets/Path/t1x_test.rptrajs', )
parser.add_argument('--dir', type=str, default='./T1X_finetune/samples_128_True/', )
parser.add_argument('--traj_step', type=int, default=10, )
parser.add_argument('--ntraj_per_rxn', type=int, default=4, )
parser.add_argument('--output', type=str, default='./rmsd_summary.csv', )

args = parser.parse_args()
if not Path(args.dir).is_dir():
    parser.error(f"Missing samples directory {args.dir}. Run sample.py first and check --dir.")
output_csv = Path(args.output)
output_csv.parent.mkdir(parents=True, exist_ok=True)

GP.update()

def write_xyz_frames(frames, filename):
    with open(filename, 'w') as f:
        for frame in frames:
            num_atoms = len(frame['atoms'])
            f.write(f"{num_atoms}\n")
            f.write("\n")
            for atom, coord in zip(frame['atoms'], frame['coordinates']):
                f.write(f"{atom} {coord[0]} {coord[1]} {coord[2]}\n")
    return 

def analyze_path_rmsd(xyzname, traj_step, ntraj_per_rxn):

    rxnid = xyzname.split("/")[-1]
    outf=open(f"{xyzname}_path_rmsd.txt", "w")
    trajframes = read_xyz_frames_advanced(xyzname + '_traj.xyz')
    trajmols = []
    for i in range(ntraj_per_rxn):
        trajmols.append([])
        for j in range(traj_step):
            trajmols[i].append(Molecule(trajframes[i * traj_step + j]["atoms"], trajframes[i * traj_step + j]["coordinates"]))
    
    refframes = read_xyz_frames_advanced(xyzname + "_reftraj.xyz")
    refmols = [Molecule(refframes[i]["atoms"], refframes[i]["coordinates"]) for i in range(len(refframes))]
    
    rmsds_to_path = []
    for i in range(ntraj_per_rxn):
        path_rmsd = np.array([
            pymatgen_rmsd(trajmols[i][j], refmols[j], ignore_chirality=True) for j in range(traj_step)
        ])
        
        mean_path_rmsd = np.mean(path_rmsd)
        rmsds_to_path.append(mean_path_rmsd)
        outf.write(f"Traj {i}: Mean Path RMSD: {mean_path_rmsd}\n")
    outf.write(f"Overall Mean Path RMSD: {np.mean(rmsds_to_path)}\n")
    outf.write(f"Overall Min Path RMSD: {np.min(rmsds_to_path)}\n")
    outf.close()
    return rxnid, rmsds_to_path

def summarize_rmsd(namelist, output_csv):
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['RXNID', 'Mean Path RMSD',  'Min Path RMSD'])
        for xyzname in namelist:
            rxnid = xyzname.split("/")[-1]
            txtfile = f"{xyzname}_path_rmsd.txt"
            if os.path.exists(txtfile):
                with open(txtfile, 'r') as f:
                    lines = f.readlines()
                    mean_path = None
                    min_path = None
                    for line in lines:
                        if 'Overall Mean Path RMSD:' in line:
                            mean_path = float(line.split(':')[1].strip())
                        
                        elif 'Overall Min Path RMSD:' in line:
                            min_path = float(line.split(':')[1].strip())
                    if mean_path is not None and min_path is not None:
                        writer.writerow([rxnid, f"{mean_path:.4f}", f"{min_path:.4f}"])
                    else:
                        print(f"Warning: Incomplete data for {rxnid}")
            else:
                print(f"Warning: {txtfile} not found")

rptrajs = RPTrajDataModule.load_rptrajs(Path(args.test_rptrajs_path))
namelist=[f"{args.dir}/{i}/{rptrajs[i].rxnid}" for i in range (len(rptrajs))]

success_num = 0
mean_rmsd_pathes = []
min_rmsd_pathes = []

# Parallel processing
num_processes = min(cpu_count(), len(namelist), 8)

with Pool(processes=num_processes) as pool:
    # Prepare arguments for each task
    args_list = [(xyzname, args.traj_step, args.ntraj_per_rxn) for xyzname in namelist]
    # Run in parallel and collect results
    results = pool.starmap(analyze_path_rmsd, args_list)

# Summarize results to CSV
summarize_rmsd(namelist, output_csv)
print(f"Summary written to {output_csv}")