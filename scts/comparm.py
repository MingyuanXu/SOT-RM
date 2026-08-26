import json 
from rdkit import Chem 
from .util.tokeniser import Vocabulary

class GPARAMS():
    def __init__(self):
        self.D_MODEL=384
        self.N_LAYERS = 12
        self.D_MESSAGE = 128
        self.D_EDGE = 128
        self.N_COORD_SETS = 64
        self.N_ATTN_HEADS = 32
        self.D_MESSAGE_HIDDEN = 128
        self.COORD_NORM = "length"
        self.SIZE_EMB = 64
        self.MAX_ATOMS = 256
        self.LR=0.0003
        self.ACC_BATCHES = 1
        self.GRADIENT_CLIP_VAL = 1.0
        self.SELF_COND = False
        self.LR_SCHEDULE = "constant"
        self.WARM_UP_STEPS = 10000

        self.TIME_ALPHA = 2.0
        self.TIME_BETA = 1.0
        self.OPTIMAL_TRANSPORT = "equivariant"
        self.SPECIAL_TOKENS = ["<PAD>", "<MASK>"]
        self.CORE_ATOMS = ["H", "C", "N", "O", "F", "P", "S", "Cl"]
        self.OTHER_ATOMS = ["Br", "B", "Al", "Si", "As", "I", "Hg", "Bi"]
        self.NEW_ATOMS = []

        # User-controlled atom embedding initialisation map.
        # When loading a pretrained checkpoint with an expanded vocabulary,
        # the embedding column for `target_element` is copied from `source_element`.
        # Used for both new atoms AND old but untrained atoms.
        # If empty, all weights are loaded as-is from the checkpoint.
        #
        # Example — only H,C,N,O were actually trained:
        #   self.ATOM_INIT_MAP = {
        #       "F": "H",  "Cl": "H", "Br": "H", "I": "H",    # halogens ← H
        #       "P": "N",  "As": "N",                          # pnictogens ← N
        #       "S": "O",  "Se": "O",                          # chalcogens ← O
        #       "Si": "C", "Ge": "C",                          # group 14 ← C
        #       "B": "C",  "Al": "C",                          # group 13 ← C
        #       "Hg": "H", "Bi": "H",                          # metals ← H
        #       "Ag": "H", "Pd": "H", "Pt": "H", "Rh": "H",   # TMs ← H
        #       "Ru": "H", "Ir": "H", "Os": "H", "Au": "H",
        #       "Ti": "H", "Zn": "H", "Cu": "H", "Ni": "H",
        #       "Co": "H", "Fe": "H",
        #   }
        self.ATOM_INIT_MAP = {}

        self.COORDS_STD_DEV=2.407038688659668 # for drugs, 1.723299503326416 for qm9
        
        self.IDX_BOND_MAP = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC,5:Chem.BondType.ZERO}
        self.BOND_IDX_MAP = {bond: idx for idx, bond in self.IDX_BOND_MAP.items()}
        
        self.NO_EMA=False
        
        self.LOSS_WEIGHT={"coords":1.0,"bonds":0.2,"energy":0.2,"sc":1.0}
        self.LOG_STEPS=50
        self.RANDOM_SEED=12345

        self.CUDA_VISIBLE_DEVICES="0,1,2,3"
        self.SCALE_OT_FACTOR=0.2
        self.BATCH_SIZE=64
        self.MINI_BATCH_SIZE=4
        self.MAX_STEPS=128
        self.CTRL_NOISE_STD=0.1
        self.WITH_DISPERSIVE_LOSS=False
        self.LAMBDA_DISPERSIVE=0.1
        self.N_FRAMES=8
        return

    def update(self):
        self.TOKENS = self.SPECIAL_TOKENS + self.CORE_ATOMS + self.OTHER_ATOMS + self.NEW_ATOMS
        self.N_BOND_TYPES = len(self.BOND_IDX_MAP.keys()) + 1
        self.VOCAB = Vocabulary(self.TOKENS)
        return 
    
    
            
def Loaddict2obj(dict,obj):
    objdict=obj.__dict__
    for i in dict.keys():
        if i not in objdict.keys():
            print ("%s not is not a standard setting option!"%i)
        objdict[i]=dict[i]
    obj.__dict__==objdict

def Update_PARAMS(obj,jsonfile):
    with open(jsonfile,'r') as f:
        jsondict=json.load(f)
        Loaddict2obj(jsondict,obj)

    obj.update()
    return obj

GP=GPARAMS()


# ============================================================
#  Weight expansion for new atom types
# ============================================================

def expand_atom_weights(state_dict, default_tokens, new_tokens, atom_init_map, size_emb=8):
    """
    Expand a checkpoint's state_dict from its original vocab to new_tokens.

    The input projection is:  feat_proj.0.weight  [d_model, vocab + size_emb + 8 + 8]
    The first `vocab` columns are one-hot atom type features.

    Logic:
      1. Infer old_tokens from the checkpoint weight shape.
      2. For atoms present in BOTH old and new → copy the checkpoint column.
      3. For atoms NEW-only (not in old ckpt) → initialise via atom_init_map
         if a mapping exists; otherwise keep random init.

    This handles two scenarios correctly:
      - Fresh expansion:  old=18 (default), new=34 → ATOM_INIT_MAP kicks in.
      - Resume training:   old=34, new=34       → all columns copied as-is.

    Args:
        state_dict:      loaded checkpoint state_dict
        default_tokens:  SPECIAL + CORE + OTHER (always 18)
        new_tokens:      current tokens = default_tokens + NEW_ATOMS
        atom_init_map:   {target_element → source_element}
        size_emb:        molecule-size embedding dimension (default 8)

    Returns:
        Expanded state_dict, or original if no change needed.
    """
    import torch

    # Infer old token list from the checkpoint weight shape
    for key in state_dict:
        if key.endswith("feat_proj.0.weight"):
            old_vocab = state_dict[key].shape[1] - size_emb - 16
            break
    else:
        return state_dict

    # old_tokens: first `old_vocab` entries of new_tokens
    # (assumes old training used the same token ordering convention)
    old_tokens = list(new_tokens[:old_vocab])
    new_vocab = len(new_tokens)

    if old_vocab == new_vocab and not atom_init_map:
        return state_dict

    old_idx = {t: i for i, t in enumerate(old_tokens)}
    new_idx = {t: i for i, t in enumerate(new_tokens)}

    def _reshape_weight(w):
        if w.dim() != 2:
            return w
        out_dim = w.shape[0]
        old_atom_w = w[:, :old_vocab]
        extra_w    = w[:, old_vocab:old_vocab + size_emb + 16]

        new_atom_w = torch.zeros(out_dim, new_vocab, dtype=w.dtype, device=w.device)

        # 1. Copy columns for atoms that existed in the old checkpoint
        for tok, old_i in old_idx.items():
            if tok in new_idx:
                new_atom_w[:, new_idx[tok]] = old_atom_w[:, old_i]

        # 2. Apply ATOM_INIT_MAP — overwrites target with source (for both old & new atoms)
        for target, source in atom_init_map.items():
            if target in new_idx:
                if source in old_idx:
                    new_atom_w[:, new_idx[target]] = old_atom_w[:, old_idx[source]]
                elif source in new_idx:
                    # source was also new, its column already copied/init'd above
                    new_atom_w[:, new_idx[target]] = new_atom_w[:, new_idx[source]]

        return torch.cat([new_atom_w, extra_w], dim=1)

    expanded = {}
    for key, w in state_dict.items():
        if key.endswith("feat_proj.0.weight"):
            expanded[key] = _reshape_weight(w)
        else:
            expanded[key] = w

    return expanded


