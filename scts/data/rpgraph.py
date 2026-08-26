import rdkit, pickle, math 
import torch 
from rdkit import Chem 
import numpy as np
from ..util.functional import rotate,adj_from_edges,one_hot_encode_tensor
from ..util.rdkit import PT,mol_from_atoms 
from ..comparm import * 
from ..util.xyz2mol import xyz2AC

def pad_tensors(tensors, pad_length, pad_value=0):
    if len(tensors) == 0:
        return torch.empty(0)
    shape = list(tensors[0].shape)
    shape[0] = pad_length
    padded = []
    for t in tensors:
        pad_size = pad_length - t.shape[0]
        if pad_size > 0:
            # 1D
            if t.dim() == 1:
                pad = torch.full((pad_size,), pad_value, dtype=t.dtype, device=t.device)
                t_padded = torch.cat([t, pad], dim=0)
            # 2D
            elif t.dim() == 2:
                pad = torch.full((pad_size, t.shape[1]), pad_value, dtype=t.dtype, device=t.device)
                t_padded = torch.cat([t, pad], dim=0)
            else:
                raise ValueError("Only support 1D or 2D tensors")
        else:
            t_padded = t[:pad_length]
        padded.append(t_padded)
    return torch.stack(padded, dim=0)

class RPGraph:
    def __init__(self, atomics, rbond_indices, rbond_types, rcoords, pbond_indices, pbond_types, pcoords, tscoords,
                  rxnid = None, tsbond_indices=None,tsbond_types=None):
        
        if len(atomics.shape)==1:
            self.atomics=self.one_hot_atomics(atomics)
        else:
            self.atomics=atomics
        self.natoms= len(self.atomics)

        self.rbond_indices = torch.tensor([[]]*2).T if rbond_indices is None else rbond_indices
        rbond_types = torch.tensor([0]*rbond_indices.shape[0]) if rbond_types is None else rbond_types

        self.tsbond_indices = torch.tensor([[]]*2).T if tsbond_indices is None else tsbond_indices
        self.tsbond_types=torch.tensor([5]*self.tsbond_indices.shape[0]) if tsbond_indices is None else tsbond_types

        if len(rbond_types.shape) == 1:
            self.rbond_types = self.one_hot_bond_types(rbond_types)
        else:
            self.rbond_types = rbond_types

        self.nrbonds= len(self.rbond_types)

        self.pbond_indices = torch.tensor([[]]*2).T if pbond_indices is None else pbond_indices
        pbond_types = torch.tensor([0]*pbond_indices.shape[0]) if pbond_types is None else pbond_types

        if len(pbond_types.shape) == 1:
            self.pbond_types = self.one_hot_bond_types(pbond_types)
        else:
            self.pbond_types = pbond_types
        
        self.npbonds= len(self.pbond_types)

        if len(tsbond_types.shape) == 1:
            self.tsbond_types = self.one_hot_bond_types(tsbond_types)
        else:
            self.tsbond_types = tsbond_types
        self.ntsbonds = len(self.tsbond_types)

        self.rcoords = torch.tensor(rcoords).float() if isinstance(rcoords, list) else rcoords.float()
        self.pcoords = torch.tensor(pcoords).float() if isinstance(pcoords, list) else pcoords.float()
        self.tscoords = torch.tensor(tscoords).float() if isinstance(tscoords, list) else tscoords.float()
        
        self.rxnid = rxnid
        return 
    
    @staticmethod
    def from_bytes(bytes):
        obj=pickle.loads(bytes)
        if obj.get("rbond_types") is not None:
            rbond_indices=obj["rbond_indices"]
            rbond_types=obj["rbond_types"]
            pbond_indices=obj["pbond_indices"]
            pbond_types=obj["pbond_types"]
        else:
            rbonds= obj["rbonds"]
            rbond_indices=rbonds[:,:2]
            rbond_types=rbonds[:,2]
            pbonds= obj["pbonds"]
            pbond_indices=pbonds[:,:2]
            pbond_types=pbonds[:,2]

        rpg=RPGraph(
            atomics=obj["atomics"],
            rbond_indices=rbond_indices,
            rbond_types=rbond_types,
            rcoords=obj["rcoords"],
            pbond_indices=pbond_indices,
            pbond_types=pbond_types,
            pcoords=obj["pcoords"],
            tscoords=obj["tscoords"],
            rxnid=obj.get("rxnid",None),
            tsbond_indices=obj.get("tsbond_indices", None),
            tsbond_types=obj.get("tsbond_types", None)
        )

        return rpg
    
    @staticmethod
    def one_hot_atomics(atomics):
        atomic_nums=[int(atomic) for atomic in atomics.tolist()]
        tokens=[PT.symbol_from_atomic(atomic)  for atomic in atomic_nums]
        one_hot_atomics=torch.tensor(GP.VOCAB.indices_from_tokens(tokens,one_hot=True))
        return one_hot_atomics

    @staticmethod
    def one_hot_bond_types(bond_types):
        one_hot_bond_types= one_hot_encode_tensor(bond_types, GP.N_BOND_TYPES)
        return one_hot_bond_types 
    
    @staticmethod
    def from_rdkit(rmol,pmol,tscoords,renergy=None,penergy=None,tsenergy=None,rxnid='rxn-x'):
        if rmol.GetNumConformers() ==0 or not rmol.GetConformer().Is3D():
            raise RuntimeError("The reactant molecule must have a 3D conformation.")
        if pmol.GetNumConformers() ==0 or not pmol.GetConformer().Is3D():
            raise RuntimeError("The product molecule must have a 3D conformation.")
        rcoords=np.array(rmol.GetConformer().GetPositions(),dtype=np.float32)
        pcoords=np.array(pmol.GetConformer().GetPositions(),dtype=np.float32)
        tscoords=np.array(tscoords,dtype=np.float32)
        atomics=[]
        for atom in rmol.GetAtoms():
            atomics.append(atom.GetAtomicNum())
        
        atomics=torch.tensor(atomics, dtype=torch.long)
        rcoords=torch.tensor(rcoords, dtype=torch.float32)
        pcoords=torch.tensor(pcoords, dtype=torch.float32)
        tscoords=torch.tensor(tscoords, dtype=torch.float32)

        rbond_indices=[]
        rbond_types=[]
        for bond in rmol.GetBonds():
            rbond_indices.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
            rbond_type=GP.BOND_IDX_MAP[bond.GetBondType()]
            if rbond_type is None:
                raise RuntimeError(f"Unsupported bond type: {bond.GetBondType()}")
            rbond_types.append(rbond_type)
        
        pbond_indices=[]
        pbond_types=[]

        for bond in pmol.GetBonds():
            if bond.GetBondType() == Chem.BondType.SINGLE:
                continue
            pbond_indices.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
            pbond_type=GP.BOND_IDX_MAP[bond.GetBondType()]
            if pbond_type is None:
                raise RuntimeError(f"Unsupported bond type: {bond.GetBondType()}")
            pbond_types.append(pbond_type)

        tsadjs,tsmol=xyz2AC( atomics.cpu().numpy(), tscoords, charge=0)
        tsbond_indices=np.stack(np.where(tsadjs>0)).T
        tsbond_indices=np.array(tsbond_indices[tsbond_indices[:,0]<tsbond_indices[:,1]])
        tsbond_types=np.array([GP.BOND_IDX_MAP[Chem.rdchem.BondType.ZERO]]*len(tsbond_indices))

        rbond_indices=torch.tensor(rbond_indices, dtype=torch.long)
        rbond_types=torch.tensor(rbond_types, dtype=torch.long)
        pbond_indices=torch.tensor(pbond_indices, dtype=torch.long)
        pbond_types=torch.tensor(pbond_types, dtype=torch.long)
        tsbond_indices=torch.tensor(tsbond_indices, dtype=torch.long)
        tsbond_types=torch.tensor(tsbond_types, dtype=torch.long)
        return RPGraph(
            atomics=atomics,
            rbond_indices=rbond_indices,
            rbond_types=rbond_types,
            rcoords=rcoords,
            pbond_indices=pbond_indices,
            pbond_types=pbond_types,
            pcoords=pcoords,
            tscoords=tscoords,
            rxnid=rxnid,
            tsbond_indices=tsbond_indices,
            tsbond_types=tsbond_types
        )
    
    def _copy_with(self, atomics=None, rbond_indices=None, rbond_types=None, rcoords=None, pbond_indices=None, pbond_types=None, pcoords=None, tscoords=None,
                  renergy=None, penergy=None, tsenergy=None,rxnid=None, tsbond_indices=None, tsbond_types=None):
        atomics = self.atomics if atomics is None else atomics
        rbond_indices = self.rbond_indices if rbond_indices is None else rbond_indices
        rbond_types = self.rbond_types if rbond_types is None else rbond_types
        pbond_indices = self.pbond_indices if pbond_indices is None else pbond_indices
        pbond_types = self.pbond_types if pbond_types is None else pbond_types

        rcoords = self.rcoords if rcoords is None else rcoords
        pcoords = self.pcoords if pcoords is None else pcoords
        tscoords = self.tscoords if tscoords is None else tscoords
        rxnid= self.rxnid if rxnid is None else rxnid
        tsbond_indices = self.tsbond_indices if tsbond_indices is None else tsbond_indices
        tsbond_types = self.tsbond_types if tsbond_indices is None else self.tsbond_types
        return RPGraph(
            atomics=atomics,
            rbond_indices=rbond_indices,
            rbond_types=rbond_types,
            rcoords=rcoords,
            pbond_indices=pbond_indices,
            pbond_types=pbond_types,
            pcoords=pcoords,
            tscoords=tscoords,
            rxnid=rxnid,
            tsbond_indices= tsbond_indices,
            tsbond_types = tsbond_types
        )
    
    def zero_com(self):
        rcoords = self.rcoords - self.rcoords.mean(dim=0, keepdim=True)
        pcoords = self.pcoords - self.pcoords.mean(dim=0, keepdim=True)
        tscoords = self.tscoords - self.tscoords.mean(dim=0, keepdim=True)

        return self._copy_with(rcoords=rcoords, pcoords=pcoords, tscoords=tscoords)
    
    def rotate(self, rotation):
        rcoords = rotate(self.rcoords, rotation)
        pcoords = rotate(self.pcoords, rotation)
        tscoords = rotate(self.tscoords, rotation)

        return self._copy_with(rcoords=rcoords, pcoords=pcoords, tscoords=tscoords)
    
    def shift(self, shift):
        rcoords = self.rcoords + shift
        pcoords = self.pcoords + shift
        tscoords = self.tscoords + shift

        return self._copy_with(rcoords=rcoords, pcoords=pcoords, tscoords=tscoords)
    
    def scale(self, scale):
        rcoords = self.rcoords * scale
        pcoords = self.pcoords * scale
        tscoords = self.tscoords * scale

        return self._copy_with(rcoords=rcoords, pcoords=pcoords, tscoords=tscoords)
    
    @property
    def radjs(self):
        rbond_indices = self.rbond_indices
        rbond_types = self.rbond_types
        return adj_from_edges(rbond_indices,rbond_types, self.natoms, symmetric=True)
    
    @property
    def padjs(self):
        pbond_indices = self.pbond_indices
        pbond_types = self.pbond_types
        return adj_from_edges(pbond_indices,pbond_types, self.natoms, symmetric=True)
    
    @property
    def tsadjs(self):
        tsbond_indices = self.tsbond_indices
        if tsbond_indices.shape[0] == 0:
            return torch.zeros((self.natoms, self.natoms), dtype=torch.float32)
        tsbond_types = torch.ones(tsbond_indices.shape[0], dtype=torch.long)
        return adj_from_edges(tsbond_indices, tsbond_types, self.natoms, symmetric=True)
    
    
    @property
    def masks(self):
        mask=torch.ones(self.natoms, dtype=torch.long)
        return mask 
    
    def set_tscoords(self, tscoords):
        tscoords = torch.tensor(tscoords, dtype=torch.float32)
        return self._copy_with(tscoords=tscoords)
    


