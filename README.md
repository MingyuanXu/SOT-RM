# SOT-RM

SOT-RM is a deep learning framework based on diffusion models for predicting chemical reaction transition states (TS) and reaction paths.

## Table of Contents

- [Installation](#installation)
- [Datasets](#datasets)
- [Model Training](#model-training)
- [Model Sampling](#model-sampling)
- [Model Evaluation](#model-evaluation)
- [Results Statistics](#results-statistics)
- [Predicting New Reactions](#predicting-new-reactions)
- [Pretrained Models](#pretrained-models)

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.12
- CUDA (GPU recommended)

### Installation Steps

1. Clone or download this project to your local machine

2. Create conda python environment for SOT-RM
```bash
conda create -n sot-rm python=3.12
```

3. Install dependencies:

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install rdkit pytorch-lightning=2.5.3
pip install ase pymatgen tqdm einops tensorboard scipy
conda install openbabel -c conda-forge 
```

4. Install the project package:

```bash
pip install -e .
```

## Datasets

Datasets are located in the `datasets/` directory, organized by two task types:

### Path Task Datasets

- **RGD1-XTB_test.rptrajs**: Test set from RGD1-XTB dataset, containing reaction path trajectory data (`.rptrajs` format)
- **t1x_test.rptrajs**: Test set from T1X dataset
- **Halo8_test.rptrajs**: Test from Halo8 dataset

### TS Task Datasets

- **RGD1-XTB_test.rpgs**: Test set from RGD1-XTB dataset, containing reaction graph data (`.rpgs` format)
- **t1+.rpgs**: T1+ dataset
- **t1x_test.rpgs**: Test set from T1X dataset
- **t1x_test_rdkit.rpgs**: T1X dataset (RDKit processed version)
- **t1x_test_xtb.rpgs**: T1X dataset (xTB processed version)
- **T1X_TMC_test.rpgs**: Test set from Transition1x-TMC datasets (including transition metals)
- **T1X_2p3p4p_test.rpgs**: Test set from Transition1x-2p3p4p datasets (including heavy mean group elements)
- **Halo8_test.rpgs**: Test set from Halo8 datasets (including Halogens)

**Data Format Description**:
- `.rptrajs`: Reaction path trajectory data, including reactant, product, and complete trajectory information
- `.rpgs`: Reaction graph data, including reactant, product, and reference transition state structures
These files can be downloaded from https://drive.google.com/drive/folders/1tg799JSqdU61DrY6E3HFmYf9FyWyl8lS?usp=drive_link or https://figshare.com/account/articles/33338826
## Model Training

### Path Task Training

#### 1. RGD1-XTB Pretraining

```bash
cd scripts/Path/RGD-XTB_pretraining
python train.py -i ctrl.json
```

**Configuration File** (`ctrl.json`):
```json
{
    "N_LAYERS": 8,          # Number of model layers
    "N_FRAMES": 10,         # Number of trajectory frames
    "LR": 0.00025,          # Learning rate
    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",  # GPUs to use
    "BATCH_SIZE": 2,        # Batch size
    "MAX_STEPS": 128        # Maximum diffusion steps
}
```

The training script will:
- Load training data from the current directory
- Use 8 GPUs for distributed training
- Train for 1000 epochs
- Save models in the `./models/` directory

#### 2. T1X Fine-tuning

```bash
cd scripts/Path/T1X_finetune
python train.py -i ctrl.json
```

Ensure you have the RGD1-XTB pretrained model before fine-tuning.

### 3. Fine-tuning to new elements
```bash
cd scripts/Path/Halo8_finetune
python train.py -i ctrl.json
```

**Configuration File** (`ctrl.json`):
```json
{
    "N_LAYERS": 8,          # Number of model layers
    "N_FRAMES": 10,         # Number of trajectory frames
    "LR": 0.00025,          # Learning rate
    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",  # GPUs to use
    "BATCH_SIZE": 2,        # Batch size
    "MAX_STEPS": 128,        # Maximum diffusion steps
    "NEW_ATOMS":["Ge", "Se", "Ag", "Pd", "Pt", "Rh", "Ru", "Ir", "Os", "Au", "Ti", "Zn", "Cu", "Ni", "Co", "Fe"],   #New elements beyond the default tokens defined in comparm.py
	"ATOM_INIT_MAP":{    
		"F": "H", "Cl": "H", "Br": "H", "I": "H",     
    	"P": "N", "As": "N",
    	"S": "O", "Se": "O",
    	"Si": "C", "Ge": "C",
    	"B": "C", "Al": "C", 
    	"Hg": "H", "Bi": "H",                         
    	"Ag": "H", "Pd": "H", "Pt": "H", "Rh": "H"}   # element-embedding transfer strategy
}
```

The training script will:
- load a dynamic token list for new elements and initialize the embedding of new elements from with pretrained elements. 
- Save models in the `./models/` directory


### TS Task Training

#### 1. RGD1-XTB Pretraining

```bash
cd scripts/TS/RGD1-xtb_pretraining
python train.py --config ctrl.json
```

#### 2. Transition1x Fine-tuning

```bash
cd scripts/TS/T1X_finetune
python train.py --config ctrl.json
```
### 3. Transition1x-2p3p4p/TMC/Halo8 Finetuning

```bash
cd scripts/TS/T1X_2p3p4p_finetune
python train.py --config ctrl.json
```

## Model Sampling

### Path Task Sampling

Batch generation of reaction paths from test set:

```bash
cd scripts/Path/RGD-XTB_pretraining
python sample.py -i ctrl_sample.json \
    --test_rptrajs_path ../../../datasets/Path/RGD1-XTB_test.rptrajs \
    --inference_steps 128 \
    --n_samples 4 \
    --ckpt_path ./PathNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

**Parameter Description**:
- `--test_rptrajs_path`: Path to test set
- `--inference_steps`: Diffusion sampling steps (1, 2, 4, 8, 16, 32, 64, 128)
- `--n_samples`: Number of samples to generate per reaction
- `--ckpt_path`: Model checkpoint path
- `--with_rp_coords`: Whether to use reactant and product coordinates as conditions

Generated trajectories are saved in the `./samples_{inference_steps}_{with_rp_coords}/` directory.

### TS Task Sampling

Batch generation of transition state structures from test set:

```bash
cd scripts/TS/RGD1-xtb_pretraining
python sample.py -i ctrl_sample.json \
    --test_rptrajs_path ../../../datasets/TS/RGD1-XTB_test.rpgs \
    --inference_steps 128 \
    --n_samples 4 \
    --ckpt_path ./TSNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

Generated transition state structures are saved in the directory specified by `--save_dir` (default: `./samples/`).

## Model Evaluation

### Path Task Evaluation

Evaluate model performance on the test set:

```bash
cd scripts/Path/RGD-XTB_pretraining
python eval.py -i ctrl_sample.json \
    --test_rptrajs_path ../../../datasets/Path/RGD1-XTB_test.rptrajs \
    --inference_steps 128 \
    --ckpt_path ./PathNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

The evaluation script outputs:
- Mean RMSD
- Total inference time

### TS Task Evaluation

```bash
cd scripts/TS/RGD1-xtb_pretraining
python eval.py -i ctrl_sample.json \
    --test_rptrajs_path ../../../datasets/TS/RGD1-XTB_test.rpgs \
    --inference_steps 128 \
    --ckpt_path ./TSNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

Evaluation results include:
- Mean RMSD
- Median RMSD
- Total inference time

## Results Statistics

### Path Task Statistics

Calculate RMSD between generated reaction paths and reference trajectories:

```bash
cd scripts/Path
python statistic.py \
    --test_rptrajs_path ../../datasets/Path/t1x_test.rptrajs \
    --dir ./T1X_finetune/samples/ \
    --traj_step 10 \
    --ntraj_per_rxn 4 \
    --output ./rmsd_summary.csv
```

**Parameter Description**:
- `--test_rptrajs_path`: Path to test set
- `--dir`: Directory with sampling results
- `--traj_step`: Number of frames per trajectory
- `--ntraj_per_rxn`: Number of trajectories generated per reaction
- `--output`: Output CSV file path

Output contains path RMSD statistics for each reaction.

### TS Task Statistics

Calculate RMSD between generated transition states and reference structures:

```bash
cd scripts/TS
python statistic.py \
    --test_rptrajs_path ../../datasets/TS/t1x_test.rpgs \
    --dir ./T1X_finetune/samples/ \
    --output ./rmsd_summary.csv
```

Output CSV contains for each reaction:
- Reaction ID
- Mean RMSD
- Minimum RMSD

## Predicting New Reactions

### Path Prediction

Predict reaction paths using reactant and product xyz files:

```bash
cd examples/Path
python predict_Path.py \
    -i ctrl_sample.json \
    -r 0/rxn7_r.xyz \
    -p 0/rxn7_p.xyz \
    --inference_steps 128 \
    --n_samples 4 \
    --ckpt_path ../../models/SOT-RM_PathNet.ckpt \
    --save_dir ./output/ \
    --with_rp_coords True \
    --rxnid rxn7
```

**Parameter Description**:
- `-i, --input`: Configuration file path
- `-r, --rxyz`: Reactant xyz file
- `-p, --pxyz`: Product xyz file
- `--inference_steps`: Diffusion sampling steps
- `--n_samples`: Number of samples to generate
- `--ckpt_path`: Pretrained model path
- `--save_dir`: Results save directory
- `--with_rp_coords`: Whether to use reactant and product coordinates
- `--rxnid`: Reaction identifier

**Example Usage**:

```bash
bash path.sh
```

Generated results include:
- `{rxnid}_traj.xyz`: Generated reaction path trajectory
- `{rxnid}_r.xyz`: Reactant structure
- `{rxnid}_p.xyz`: Product structure

### TS Prediction

Predict transition state structures for reactions:

```bash
cd examples/TS
python predict_TS.py \
    -c ctrl_sample.json \
    -r 0/rxn7_r.xyz \
    -p 0/rxn7_p.xyz \
    --ckpt_path ../../models/SOT-RM_TSNet.ckpt \
    --save_dir ./output/ \
    --inference_steps 128 \
    --n_samples 1 \
    --with_rp_coords False \
    --rxnid rxn7
```

**Example Usage**:

```bash
bash ts.sh
```

Generated results include:
- `{rxnid}_ts.xyz`: Generated transition state structure candidates
- `{rxnid}_ref.xyz`: Reference structure (if provided)

## Pretrained Models

The `models/` directory contains the following pretrained models:

### Path Models

1. **PathNet_on_RGD1-XTB.ckpt**
   - Reaction path generation model pretrained on RGD1-XTB dataset
   - For direct prediction on RGD1-XTB test set or initialization for T1X fine-tuning

2. **SOT-RM_PathNet.ckpt**
   - Path model trained with SOT-RM (Shortcut Optimized Training with Reaction Mapping) method
   - Recommended for practical reaction path prediction

3. **PathNet_on_Halo8.ckpt**
   - Path model pretrained on RGD1-XTB and finetuned on Halo8

### TS Models

1. **TSNet_on_RGD1-XTB.ckpt**
   - Transition state generation model pretrained on RGD1-XTB dataset
   - For direct prediction on RGD1-XTB test set or initialization for fine-tuning

2. **SOT-RM_TSNet.ckpt**
   - TS model pretrained on RGD1-XTB and finetuned on Transition1x

3. **TSNet_on_T1X_2p3p4p.ckpt**
   - TS model pretrained on RGD1-XTB and finetuned on Transition1x_2p3p4p

4. **TSNet_on_T1X_TMC.ckpt**
   - TS model pretrained on RGD1-XTB and finetuned on Transition1x_TMC

5. **TSNet_on_Halo8.ckpt**
   - TS model pretrained on RGD1-XTB and finetuned on Halo8

These model checkpoints are avaliable from https://figshare.com/account/articles/33338826 or https://drive.google.com/drive/folders/1tg799JSqdU61DrY6E3HFmYf9FyWyl8lS?usp=drive_link

### Model Selection Recommendations

- **Direct Prediction**: Use `SOT-RM_PathNet.ckpt` and `SOT-RM_TSNet.ckpt`
- **Fine-tuning**: Start from `PathNet_on_RGD1-XTB.ckpt` or `TSNet_on_RGD1-XTB.ckpt`
- **Performance Comparison**: Evaluate using corresponding pretrained models on respective test sets

## Project Structure

```
.
├── datasets/              # Datasets
│   ├── Path/             # Reaction path data
│   └── TS/               # Transition state data
├── examples/             # Prediction examples
│   ├── Path/             # Path prediction examples
│   └── TS/               # TS prediction examples
├── models/               # Pretrained models
├── scripts/              # Training and evaluation scripts
│   ├── Path/             # Path task scripts
│   │   ├── RGD-XTB_pretraining/
│   │   └── T1X_finetune/
│   └── TS/               # TS task scripts
│       ├── RGD1-xtb_pretraining/
│       └── T1X_finetune/
├── scts/                 # Core codebase
│   ├── data/             # Data processing modules
│   ├── models/           # Model definitions
│   └── util/             # Utility functions
├── setup.py              # Installation script
└── README.md             # This file
```

## Notes

1. **GPU Usage**: Training and sampling are recommended on GPU; specify via `CUDA_VISIBLE_DEVICES` environment variable or configuration file
2. **Memory Requirements**: Full training requires multi-GPU environment; at least 4 GPUs recommended
3. **Sampling Steps**: Larger `inference_steps` generally produce better quality but require longer computation time
4. **Batch Size**: Adjust `batchsize` and `mini_batchsize` according to GPU memory

## Citation

If you use this project, please cite the relevant paper.

## Contact

For questions, please contact: mingyuan.xu.sci@gmail.com
