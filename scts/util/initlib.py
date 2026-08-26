"""Util file for Equinv scripts"""

import math
import resource
from pathlib import Path

import numpy as np
import torch
from openbabel import pybel
from rdkit import RDLogger
from rdkit import Chem 

from torchmetrics import MetricCollection
from tqdm import tqdm

from .functional import one_hot_encode_tensor 
from ..comparm import GP
from .rdkit import PT


def disable_lib_stdout():
    pybel.ob.obErrorLog.StopLogging()
    RDLogger.DisableLog("rdApp.*")


# Need to ensure the limits are large enough when using OT since lots of preprocessing needs to be done on the batches
# OT seems to cause a problem when there are not enough allowed open FDs
def configure_fs(limit=4096):
    """
    Try to increase the limit on open file descriptors
    If not possible use a different strategy for sharing files in torch
    """

    n_file_resource = resource.RLIMIT_NOFILE
    soft_limit, hard_limit = resource.getrlimit(n_file_resource)

    print(f"Current limits (soft, hard): {(soft_limit, hard_limit)}")

    if limit > soft_limit:
        try:
            print(f"Attempting to increase open file limit to {limit}...")
            resource.setrlimit(n_file_resource, (limit, hard_limit))
            print("Limit changed successfully!")

        except Exception:
            print("Limit change unsuccessful. Using torch file_system file sharing strategy instead.")

            import torch.multiprocessing

            torch.multiprocessing.set_sharing_strategy("file_system")

    else:
        print("Open file limit already sufficiently large.")

from ..data.rpgraph import RPGraph
from .xyz2mol import xyz2mol,xyz2AC,read_xyz_file,write_xyz_file
import pickle  

def create_RPGraph_for_prediction(rxyz, pxyz, rxnid="test"):

    ratomics,_,rcoords=read_xyz_file(rxyz,look_for_charge=False)
    patomics,_,pcoords=read_xyz_file(pxyz,look_for_charge=False)

    radjs,rmol=xyz2AC( ratomics, rcoords, charge=0)
    rbond_indices=np.stack(np.where(radjs>0)).T
    rbond_indices=np.array(rbond_indices[rbond_indices[:,0]<rbond_indices[:,1]])
    rbond_types=np.array([GP.BOND_IDX_MAP[Chem.rdchem.BondType.ZERO]]*len(rbond_indices))
    padjs,pmol=xyz2AC( ratomics, pcoords, charge=0)
    pbond_indices=np.stack(np.where(padjs>0)).T
    pbond_indices=np.array(pbond_indices[pbond_indices[:,0]<pbond_indices[:,1]])
    pbond_types=np.array([GP.BOND_IDX_MAP[Chem.rdchem.BondType.ZERO]]*len(pbond_indices))

    rpgdict={
            'atomics':torch.tensor(ratomics,dtype=torch.long),
            'rcoords':torch.tensor(rcoords,dtype=torch.float),
            'pcoords':torch.tensor(pcoords,dtype=torch.float),
            'tscoords':torch.zeros_like(torch.tensor(rcoords,dtype=torch.float)),
            'rbond_indices':torch.tensor(rbond_indices,dtype=torch.long),
            'rbond_types':torch.tensor(rbond_types,dtype=torch.long),
            'pbond_indices':torch.tensor(pbond_indices,dtype=torch.long),
            'pbond_types':torch.tensor(pbond_types,dtype=torch.long),
            'tsbond_indices':torch.tensor(rbond_indices,dtype=torch.long),
            'tsbond_types':torch.tensor(rbond_types,dtype=torch.long),
            'rxnid':rxnid,
        }
    data=pickle.dumps(rpgdict)

    rpg=RPGraph.from_bytes(data)
    return rpg 

from ..data.rptraj import RPTraj

def create_RPTraj_for_prediction(rxyz, pxyz, rxnid="test"):

    ratomics,_,rcoords=read_xyz_file(rxyz,look_for_charge=False)
    patomics,_,pcoords=read_xyz_file(pxyz,look_for_charge=False)

    radjs,rmol=xyz2AC( ratomics, rcoords, charge=0)
    rbond_indices=np.stack(np.where(radjs>0)).T
    rbond_indices=np.array(rbond_indices[rbond_indices[:,0]<rbond_indices[:,1]])
    rbond_types=np.array([GP.BOND_IDX_MAP[Chem.rdchem.BondType.ZERO]]*len(rbond_indices))
    padjs,pmol=xyz2AC( ratomics, pcoords, charge=0)
    pbond_indices=np.stack(np.where(padjs>0)).T
    pbond_indices=np.array(pbond_indices[pbond_indices[:,0]<pbond_indices[:,1]])
    pbond_types=np.array([GP.BOND_IDX_MAP[Chem.rdchem.BondType.ZERO]]*len(pbond_indices))

    rpgdict={
            'atomics':torch.tensor(ratomics,dtype=torch.long),
            'rcoords':torch.tensor(rcoords,dtype=torch.float),
            'pcoords':torch.tensor(pcoords,dtype=torch.float),
            'rbond_indices':torch.tensor(rbond_indices,dtype=torch.long),
            'rbond_types':torch.tensor(rbond_types,dtype=torch.long),
            'pbond_indices':torch.tensor(pbond_indices,dtype=torch.long),
            'pbond_types':torch.tensor(pbond_types,dtype=torch.long),
            'trajcoords':torch.zeros((10,len(ratomics),3),dtype=torch.float),
            'rxnid':rxnid,
        }
    data=pickle.dumps(rpgdict)

    rpg=RPTraj.from_bytes(data)
    return rpg 