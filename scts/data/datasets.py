import torch 
import numpy as np
from ..util.functional import inter_distances
import math 
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from ..util.functional import rotate,adj_from_edges
from .rpgraph import RPGraph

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

class RPGDataset(torch.utils.data.Dataset):
    def __init__(self, rpgs, vocab, n_bond_types, max_atoms=50, coord_std=1.0, 
                 scale_ot=False, equivariant_ot=True,batch_ot=False, scale_ot_factor=0.2, 
                 mini_batch_size=64, coord_noise_std=0.1, 
                 mode="train"):
        
        super().__init__()
        self.rpgs = rpgs
        self.vocab = vocab
        self.n_bond_types = n_bond_types
        self.coord_std = coord_std
        self.coord_noise_std = coord_noise_std
        self.max_atoms = max_atoms
        self.coord_dist=torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
        self.scale_ot=scale_ot
        self.scale_ot_factor = scale_ot_factor
        self.batch_ot=batch_ot
        self.equivariant_ot=equivariant_ot
        self.mini_batch_size=mini_batch_size
        self.mode=mode

    def sample(self,n_samples):
        random_indices = np.random.choice(len(self.rpgs), n_samples, replace=False)
        self.rpgs= [self.rpgs[i] for i in random_indices]
        return 
    
    def __len__(self):
        return math.ceil(len(self.rpgs)/self.mini_batch_size)
    
    def _get_minibatch_of_rpgs(self, item):
        rpgs = self.rpgs[item*self.mini_batch_size:(item+1)*self.mini_batch_size]
        
        if len(rpgs) < self.mini_batch_size:
            rpgs = rpgs+self.rpgs[:self.mini_batch_size-len(rpgs)]

        mini_batch=[]        
        for rpg in rpgs:
            if self.mode=="train":
                rotation = tuple(np.random.rand(3) * np.pi * 2)
            else:
                rotation=tuple(np.array([0,0,0]))
            rpg = rpg.scale(1/self.coord_std).rotate(rotation).zero_com()
            mini_batch.append(rpg)
        return mini_batch
    
    def _sample_noise_coords_list(self):
        noise_coords=[self.coord_dist.sample((self.max_atoms,3)) for _ in range(self.mini_batch_size)]
        noise_coords_list=[]

        for coord in noise_coords:
            if self.scale_ot:
                coord=coord*np.log(self.max_atoms+1)*self.scale_ot_factor
            coord=coord- coord.mean(dim=0, keepdim=True)
            noise_coords_list.append(coord)

        return noise_coords_list

    def batch_ot_map(self,rcl,ncl):
        noise_matrix = []
        cost_matrix = []
        # Create matrix with to mols on outer axis and from mols on inner axis

        for rcoords in rcl:
            best_noise_coords = [self.equivariant_map(noise_coords, rcoords) for noise_coords in ncl]
            best_costs = [self._match_cost(noise_coords, rcoords) for noise_coords in best_noise_coords]

            noise_matrix.append(best_noise_coords)
            cost_matrix.append(best_costs)

        row_indices, col_indices = linear_sum_assignment(np.array(cost_matrix))
        best_noise_coords = [noise_matrix[r][c] for r, c in zip(row_indices, col_indices)]

        return best_noise_coords

    def __getitem__(self, item):
        rpgs=self._get_minibatch_of_rpgs(item)
        rcl=[rpgs[i].rcoords for i in range(len(rpgs))]
        ncl=self._sample_noise_coords_list()
        if self.batch_ot:
            best_noise_coords=self.batch_ot_map(rcl,ncl)
        else:
            best_noise_coords= [self.equivariant_map(noise_coords, rcoords) for noise_coords, rcoords in zip(ncl, rcl)]
        
        atomics_tensor = pad_tensors([rpg.atomics for rpg in rpgs], self.max_atoms, pad_value=0)
        rcoords_tensor = pad_tensors([rpg.rcoords for rpg in rpgs], self.max_atoms, pad_value=0.0)
        pcoords_tensor = pad_tensors([rpg.pcoords for rpg in rpgs], self.max_atoms, pad_value=0.0)

        tscoords_tensor = pad_tensors([rpg.tscoords for rpg in rpgs], self.max_atoms, pad_value=0.0)
        noise_coords_tensor=pad_tensors(best_noise_coords, self.max_atoms, pad_value=0.0)

        radjs_tensor=torch.stack([adj_from_edges(rpg.rbond_indices,rpg.rbond_types,self.max_atoms,symmetric=True) for rpg in rpgs])
        padjs_tensor=torch.stack([adj_from_edges(rpg.pbond_indices,rpg.pbond_types,self.max_atoms,symmetric=True) for rpg in rpgs])
        tsadjs_tensor=torch.stack([adj_from_edges(rpg.tsbond_indices,rpg.tsbond_types,self.max_atoms,symmetric=True) for rpg in rpgs])


        masks = pad_tensors([rpg.masks for rpg in rpgs], self.max_atoms, pad_value=0)
        natoms=torch.tensor([rpg.natoms for rpg in rpgs], dtype=torch.long)

        data_batch={"atomics":atomics_tensor.float(),
                    "rcoords":rcoords_tensor.float(),
                    "pcoords":pcoords_tensor.float(),
                    "tscoords":tscoords_tensor.float(),
                    "noise":noise_coords_tensor.float(),
                    
                    "radjs":radjs_tensor.float(),
                    "padjs":padjs_tensor.float(),
                    "tsadjs":tsadjs_tensor.float(),

                    "masks":masks.long(),
                    "natoms":natoms.long(),    
                    }
        
        return data_batch

    def equivariant_map(self,noise_coords,rcoords):
        natoms=len(rcoords)

        noise_coords=noise_coords[:natoms]
        noise_coords=noise_coords - noise_coords.mean(dim=0, keepdim=True)
        
        if not self.equivariant_ot:
            return noise_coords
    
        cost=inter_distances(rcoords,noise_coords,sqrd=True)
         
        _,noise_indices=linear_sum_assignment(cost.numpy())
        
        noise_coords=noise_coords[noise_indices]

        rotation,_=Rotation.align_vectors(rcoords,noise_coords)
        noise_coords=rotate(noise_coords,rotation)

        return noise_coords
    
    def _match_cost(self, noise_coords, rcoords):
        sqrd_dists = inter_distances(noise_coords, rcoords, sqrd=True)
        mse= sqrd_dists.mean().item()
        return mse
    
    def _match_cost_list(self, ncl,rpgl):
        costs=[]
        for i in range(len(rpgl.rpgs)):
            natoms=rpgl.rpgs[i].natoms
            noise_coords=ncl[i][:natoms]
            sqrd_dists = inter_distances(noise_coords,rpgl.rpgs[i].rcoords, sqrd=True)
            mse = sqrd_dists.mean().item()
            costs.append(mse)
        costs=torch.tensor(costs).mean().item()
        return costs 