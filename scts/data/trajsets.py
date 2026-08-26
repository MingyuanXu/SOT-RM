import torch 
import numpy as np
from ..util.functional import inter_distances
import math 
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from ..util.functional import rotate,adj_from_edges
from .rptraj import RPTraj
from .datasets import pad_tensors

class RPTrajDataset(torch.utils.data.Dataset):
    def __init__(self, rptrajs, vocab, n_bond_types, max_atoms=50, coord_std=1.0, 
                 scale_ot=False, equivariant_ot=True, batch_ot=False, scale_ot_factor=0.2, 
                 mini_batch_size=64, coord_noise_std=0.1, nframe_in_traj=8,
                 mode="train"):
        
        super().__init__()
        self.rptrajs = rptrajs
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
        self.nframe_in_traj=nframe_in_traj
        self.mode=mode
        
    def sample(self,n_samples):
        random_indices = np.random.choice(len(self.rptrajs), n_samples, replace=False)
        self.rptrajs= [self.rptrajs[i] for i in random_indices]
        return 
    
    def __len__(self):
        return math.ceil(len(self.rptrajs)/self.mini_batch_size)
    
    def _get_minibatch_of_rptrajs(self, item):
        rptrajs = self.rptrajs[item*self.mini_batch_size:(item+1)*self.mini_batch_size]
        
        if len(rptrajs) < self.mini_batch_size:
            rptrajs = rptrajs+self.rptrajs[:self.mini_batch_size-len(rptrajs)]
        
        mini_batch=[]        
        for rptraj in rptrajs:
            if self.mode=="train":
                rotation = tuple(np.random.rand(3) * np.pi * 2)
            else:
                rotation=tuple(np.array([0,0,0]))
            rptraj = rptraj.scale(1/self.coord_std).rotate(rotation).zero_com()
            mini_batch.append(rptraj)
        return mini_batch
    
    def _sample_noise_traj_coords_list(self):
        noise_traj_coords=[self.coord_dist.sample((self.nframe_in_traj,self.max_atoms,3)) for _ in range(self.mini_batch_size)]
        noise_traj_coords_list=[]

        for traj_coords in noise_traj_coords:
            if self.scale_ot:
                traj_coords=traj_coords*np.log(self.max_atoms+1)*self.scale_ot_factor
            # 对每一帧进行中心化
            traj_coords=traj_coords- traj_coords.mean(dim=1, keepdim=True)
            noise_traj_coords_list.append(traj_coords)

        return noise_traj_coords_list

    def batch_ot_map(self,rcl,ncl):
        noise_matrix = []
        cost_matrix = []
        # Create matrix with to mols on outer axis and from mols on inner axis

        for rcoords in rcl:
            best_noise_traj_coords = [self.equivariant_map_traj(noise_traj_coords, rcoords) for noise_traj_coords in ncl]
            best_costs = [self._match_cost_traj(noise_traj_coords, rcoords) for noise_traj_coords in best_noise_traj_coords]

            noise_matrix.append(best_noise_traj_coords)
            cost_matrix.append(best_costs)

        row_indices, col_indices = linear_sum_assignment(np.array(cost_matrix))
        best_noise_traj_coords = [noise_matrix[r][c] for r, c in zip(row_indices, col_indices)]

        return best_noise_traj_coords

    def __getitem__(self, item):
        rptrajs=self._get_minibatch_of_rptrajs(item)
        rcl=[rptraj.rcoords for rptraj in rptrajs]
        ncl=self._sample_noise_traj_coords_list()
        if self.batch_ot:
            best_noise_traj_coords=self.batch_ot_map(rcl,ncl)
        else:
            best_noise_traj_coords= [self.equivariant_map_traj(noise_traj_coords, rcoords) for noise_traj_coords, rcoords in zip(ncl, rcl)]
        
        atomics_tensor = pad_tensors([rptraj.atomics for rptraj in rptrajs], self.max_atoms, pad_value=0)
        

        rcoords_tensor = pad_tensors([rptraj.rcoords for rptraj in rptrajs], self.max_atoms, pad_value=0.0)
        pcoords_tensor = pad_tensors([rptraj.pcoords for rptraj in rptrajs], self.max_atoms, pad_value=0.0)

        # 轨迹坐标需要特殊处理，shape为 (batch_size, nframes, max_atoms, 3)
        trajcoords_list = [rptraj.trajcoords for rptraj in rptrajs]
        trajcoords_tensor = self._pad_traj_tensors(trajcoords_list, self.max_atoms, self.nframe_in_traj, pad_value=0.0)
        
        # 噪声轨迹坐标
        noise_traj_tensor = self._pad_traj_tensors(best_noise_traj_coords, self.max_atoms, self.nframe_in_traj, pad_value=0.0)

        radjs_tensor=torch.stack([adj_from_edges(rptraj.rbond_indices,rptraj.rbond_types,self.max_atoms,symmetric=True) for rptraj in rptrajs])
        padjs_tensor=torch.stack([adj_from_edges(rptraj.pbond_indices,rptraj.pbond_types,self.max_atoms,symmetric=True) for rptraj in rptrajs])
   
        masks = pad_tensors([rptraj.masks for rptraj in rptrajs], self.max_atoms, pad_value=0)
        natoms=torch.tensor([rptraj.natoms for rptraj in rptrajs], dtype=torch.long)

        data_batch={"atomics":atomics_tensor.float(),
                    "rcoords":rcoords_tensor.float(),
                    "pcoords":pcoords_tensor.float(),
                    "trajcoords":trajcoords_tensor.float(),
                    "noisecoords":noise_traj_tensor.float(),
                    "radjs":radjs_tensor.float(),
                    "padjs":padjs_tensor.float(),
                    "masks":masks.long(),
                    "natoms":natoms.long(),    
                    }
        
        return data_batch

    def _pad_traj_tensors(self, traj_list, max_atoms, nframes, pad_value=0.0):
        """
        处理轨迹坐标的padding，确保所有轨迹具有相同的形状
        Args:
            traj_list: list of tensors with shape (nframes, natoms, 3)
            max_atoms: 最大原子数
            nframes: 轨迹帧数
        Returns:
            padded tensor with shape (batch_size, nframes, max_atoms, 3)
        """
        padded_trajs = []
        for traj in traj_list:
            if isinstance(traj, list):
                traj = torch.tensor(traj, dtype=torch.float32)
            
            current_frames, current_atoms, _ = traj.shape
            
            # 先在原子维度padding
            if current_atoms < max_atoms:
                atom_pad = torch.full((current_frames, max_atoms - current_atoms, 3), 
                                    pad_value, dtype=traj.dtype, device=traj.device)
                traj = torch.cat([traj, atom_pad], dim=1)
            else:
                traj = traj[:, :max_atoms, :]
            
            # 再在帧维度padding
            if current_frames < nframes:
                frame_pad = torch.full((nframes - current_frames, max_atoms, 3), 
                                     pad_value, dtype=traj.dtype, device=traj.device)
                traj = torch.cat([traj, frame_pad], dim=0)
            else:
                traj = traj[:nframes, :, :]
                
            padded_trajs.append(traj)
        
        return torch.stack(padded_trajs, dim=0)

    def equivariant_map_traj(self, noise_traj_coords, rcoords):
        """
        对轨迹进行等变的最优输运映射
        Args:
            noise_traj_coords: shape (nframes, max_atoms, 3)
            rcoords: shape (natoms, 3)
        Returns:
            mapped noise trajectory
        """
        natoms = len(rcoords)
        nframes = noise_traj_coords.shape[0]
        
        # 截取实际原子数量
        noise_traj_coords = noise_traj_coords[:, :natoms, :]
        
        # 对每一帧进行中心化
        noise_traj_coords = noise_traj_coords - noise_traj_coords.mean(dim=1, keepdim=True)
        
        if not self.equivariant_ot:
            return noise_traj_coords
        
        # 对每一帧进行最优输运
        mapped_traj = []
        for frame_idx in range(nframes):
            frame_coords = noise_traj_coords[frame_idx]  # shape: (natoms, 3)
            
            # 计算cost matrix
            cost = inter_distances(rcoords, frame_coords, sqrd=True)
            
            # Hungarian算法找最优匹配
            _, noise_indices = linear_sum_assignment(cost.numpy())
            
            # 重新排列噪声坐标
            frame_coords = frame_coords[noise_indices]
            
            # 使用Procrustes分析进行旋转对齐
            try:
                rotation, _ = Rotation.align_vectors(rcoords.numpy(), frame_coords.numpy())
                frame_coords = torch.tensor(rotation.apply(frame_coords.numpy()), dtype=torch.float32)
            except:
                # 如果对齐失败，保持原样
                pass
            
            mapped_traj.append(frame_coords)
        
        return torch.stack(mapped_traj, dim=0)

    def _match_cost_traj(self, noise_traj_coords, rcoords):
        """
        计算轨迹与参考结构的匹配成本
        """

        natoms = len(rcoords)
        costs = []
        
        for frame_idx in range(noise_traj_coords.shape[0]):
            frame_coords = noise_traj_coords[frame_idx, :natoms, :]
            sqrd_dists = inter_distances(frame_coords, rcoords, sqrd=True)
            costs.append(sqrd_dists.mean().item())
        
        return np.mean(costs)
