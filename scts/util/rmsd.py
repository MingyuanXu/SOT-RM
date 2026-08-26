
import numpy as np
from scipy.spatial.transform import Rotation
def read_xyz_frames_advanced(filename, return_arrays=True):
    """
    读取多帧XYZ文件
    
    参数:
        filename: XYZ文件名
        return_arrays: 是否返回numpy数组格式的坐标
        
    返回:
        frames: 列表，每个元素是一帧的结构数据字典
    """
    frames = []
    
    with open(filename, 'r') as file:
        lines = file.readlines()
    
    i = 0
    frame_count = 0
    
    while i < len(lines):
        # 跳过空行
        if not lines[i].strip():
            i += 1
            continue
            
        try:
            # 读取原子数
            num_atoms = int(lines[i].strip())
            i += 1
            
            if i >= len(lines):
                break
                
            # 读取注释行
            comment = lines[i].strip()
            i += 1
            
            # 读取原子坐标
            atoms = []
            coordinates = []
            
            for j in range(num_atoms):
                if i >= len(lines):
                    break
                    
                parts = lines[i].strip().split()
                if len(parts) >= 4:
                    atom_symbol = parts[0]
                    x, y, z = map(float, parts[1:4])
                    
                    atoms.append(atom_symbol)
                    coordinates.append([x, y, z])
                    i += 1
                else:
                    i += 1  # 跳过格式错误的行
            
            if len(coordinates) == num_atoms:
                # 保存帧数据
                frame_data = {
                    'frame_id': frame_count,
                    'num_atoms': num_atoms,
                    'comment': comment,
                    'atoms': atoms
                }
                
                if return_arrays:
                    frame_data['coordinates'] = np.array(coordinates)
                else:
                    frame_data['coordinates'] = coordinates
                
                frames.append(frame_data)
                frame_count += 1
            else:
                print(f"警告: 第 {frame_count+1} 帧原子数不匹配，期望 {num_atoms}，实际 {len(coordinates)}")
                
        except (ValueError, IndexError) as e:
            print(f"解析第 {frame_count+1} 帧时出错: {e}")
            # 尝试跳过当前帧，继续读取下一帧
            i += 1
    
    #print(f"成功读取 {len(frames)} 帧结构")
    return frames

import numpy as np

def kabsch_rmsd(coords1, coords2):
    """
    使用Kabsch算法计算最优叠加后的RMSD
    
    参数:
        coords1: 参考坐标数组
        coords2: 需要叠加的坐标数组
        
    返回:
        rmsd: 叠加后的RMSD
        rotated_coords: 叠加后的坐标
    """
    assert coords1.shape == coords2.shape, "坐标数组形状必须相同"
    
    # 中心化坐标
    center1 = np.mean(coords1, axis=0)
    center2 = np.mean(coords2, axis=0)
    p = coords1 - center1
    q = coords2 - center2
    rotation,_ = Rotation.align_vectors(p, q)
    aligned_q=rotation.apply(q)
    rmsd = np.sqrt(np.sum((p - aligned_q) ** 2, axis=-1).mean()/3) 
    return rmsd

from scipy.spatial.distance import cdist

def dmae(coords1,coords2):
    natoms=coords1.shape[0]
    dist_mat1=cdist(coords1,coords1, metric='euclidean')
    dist_mat2=cdist(coords2,coords2, metric='euclidean')
    dmae_value = np.triu(np.abs(dist_mat1 - dist_mat2)).sum()/(natoms*(natoms-1))*2
    return dmae_value

def mass_weighted_kabsch_align(coords_ref, coords_mov, masses):
    """
    质量加权的Kabsch叠合与RMSD计算。

    参数:
        coords_ref: (N,3) 参考坐标
        coords_mov: (N,3) 需要叠合的坐标
        masses:    (N,)   原子质量

    返回:
        rmsd:      加权RMSD
        aligned:   叠合后的coords_mov坐标（平移+旋转后）
    """
    coords_ref = np.asarray(coords_ref, dtype=float)
    coords_mov = np.asarray(coords_mov, dtype=float)
    masses = np.asarray(masses, dtype=float).reshape(-1)
    assert coords_ref.shape == coords_mov.shape, "坐标数组形状必须相同"
    assert coords_ref.shape[0] == masses.shape[0], "质量数组长度需与原子数一致"

    w = masses[:, None]  # (N,1)
    w_sum = w.sum()

    # 质量加权质心
    c_ref = (w * coords_ref).sum(axis=0) / w_sum
    c_mov = (w * coords_mov).sum(axis=0) / w_sum

    P = coords_ref - c_ref
    Q = coords_mov - c_mov

    # 加权协方差矩阵
    H = P.T @ (w * Q)  # (3,3)

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # 处理反射
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    Q_rot = Q @ R  # 旋转后的去质心坐标
    aligned = Q_rot + c_ref  # 平移回参考质心

    rmsd = np.sqrt((w * (P - Q_rot) ** 2).sum() / w_sum)

    return rmsd, aligned

