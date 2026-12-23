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

The commands below were tested with Python 3.12, PyTorch 2.8.0 and a CUDA GPU.
Start each block that begins with `cd` at the project root. Run the installation
commands in order from that root.

### Installation Steps

1. Clone or download this project to your local machine
2. Create conda python environment for SOT-RM

```bash
conda create -n sot-rm python=3.12
conda activate sot-rm
```

3. Install dependencies:

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install rdkit pytorch-lightning==2.5.3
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
- **Additional reaction graphs**: The file previously listed as `orgreact.rpgs` is named `t1+.rpgs` in the Figshare archive and `OrgReact.rpgs` on Google Drive. Use the exact filename and capitalization in the file path.
- **t1x_test.rpgs**: Test set from T1X dataset
- **t1x_test_rdkit.rpgs**: T1X dataset (RDKit processed version)
- **t1x_test_xtb.rpgs**: T1X dataset (xTB processed version)
- **T1X_TMC.rpgs**: Test set from Transition1x-TMC datasets (including transition metals)
- **T1X_2p3p4p.rpgs**: Test set from Transition1x-2p3p4p datasets (including heavy mean group elements)
- **Halo8_test.rpgs**: Test set from Halo8 datasets (including Halogens)

**Data Format Description**:

- `.rptrajs`: Reaction path trajectory data, including reactant, product, and complete trajectory information
- `.rpgs`: Reaction graph data, including reactant, product, and reference transition state structures

Download `datasets.zip` from [Figshare](https://figshare.com/articles/journal_contribution/SOT-RM/33338826) and extract it in the project root, or download the `datasets/` folder from [Google Drive](https://drive.google.com/drive/folders/1tg799JSqdU61DrY6E3HFmYf9FyWyl8lS?usp=drive_link).

## Model Training

The files listed above are for testing. For training, supply the matching
training and validation splits separately. Each directory below is relative
to its own `train.py`. Use `--data_dir /path/to/splits` to override the
directory. Keep the two split filenames exactly as shown.

| Script directory under `scripts/`                                        | Default data directory         | Required files                     |
| -------------------------------------------------------------------------- | ------------------------------ | ---------------------------------- |
| `Path/RGD-XTB_pretraining`                                               | `./`                         | `train.rptrajs`, `val.rptrajs` |
| `Path/T1X_finetune`                                                      | `../datasets/path_datasets/` | `train.rptrajs`, `val.rptrajs` |
| `Path/Halo8_finetune`                                                    | `./datasets/`                | `train.rptrajs`, `val.rptrajs` |
| `TS/RGD1-xtb_pretraining`, `TS/T1X_finetune`                           | `./`                         | `train.rpgs`, `val.rpgs`       |
| `TS/T1X_2p3p4p_finetune`, `TS/T1X_TMC_finetune`, `TS/Halo8_finetune` | `./datasets/`                | `train.rpgs`, `val.rpgs`       |

By default, the JSON files select GPU 0. An exported `CUDA_VISIBLE_DEVICES`
takes priority. Training uses the number of visible GPUs. For example,
`export CUDA_VISIBLE_DEVICES=0,1` selects two GPUs.

Both pretraining scripts start from random weights. Add `--epochs 1` for a
one-epoch check. The default schedules are 1,000 epochs for Path pretraining
and all fine-tuning runs, and 1,000,000 for TS pretraining. Training writes
checkpoints under `./models/` unless you set `--save_dir`. Use a separate
directory for a short run to keep existing results intact.

Fine-tuning defaults to the corresponding RGD1-XTB weights in the project
`models/` directory. To use a new pretraining run, add
`--ckpt_path ../RGD-XTB_pretraining/models/last.ckpt` for Path or
`--ckpt_path ../RGD1-xtb_pretraining/models/last.ckpt` for TS.

### Path Task Training

#### 1. RGD1-XTB Pretraining

```bash
cd scripts/Path/RGD-XTB_pretraining
python train.py -i ctrl.json
```

The supplied `ctrl.json` uses eight layers, ten trajectory frames, a batch
size of two and 128 diffusion steps. Edit this file to change the settings.

#### 2. T1X Fine-tuning

```bash
cd scripts/Path/T1X_finetune
python train.py -i ctrl.json
```

Ensure you have the RGD1-XTB pretrained model before fine-tuning.

#### 3. Halo8 fine-tuning

```bash
cd scripts/Path/Halo8_finetune
python train.py -i ctrl.json
```

Use the supplied Halo8 configuration for this task.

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

#### 3. Transition1x-2p3p4p, TMC and Halo8 fine-tuning

```bash
cd scripts/TS/T1X_2p3p4p_finetune
python train.py --config ctrl.json
```

```bash
cd scripts/TS/T1X_TMC_finetune
python train.py --config ctrl.json
```

```bash
cd scripts/TS/Halo8_finetune
python train.py --config ctrl.json
```

The extended TS configurations use `NEW_ATOMS` and `ATOM_INIT_MAP` to
initialize embeddings when loading pretrained weights.

## Model Sampling

Each task directory listed above has a `sample.py` and an `eval.py`.
In that directory, run `python sample.py -i ctrl_sample.json` or
`python eval.py -i ctrl_sample.json` to use the corresponding test file and
published weights. Override `--ckpt_path` with `./models/last.ckpt` to use
your own run. Use `--with_rp_coords True` or `--with_rp_coords False`
to enable or disable coordinate conditioning. TS scripts accept both
`--test_rpgs_path` and its older alias `--test_rptrajs_path`.

### Path Task Sampling

Batch generation of reaction paths from test set:

```bash
cd scripts/Path/RGD-XTB_pretraining
python sample.py -i ctrl_sample.json \
    --test_rptrajs_path ../../../datasets/Path/RGD1-XTB_test.rptrajs \
    --inference_steps 128 \
    --n_samples 4 \
    --ckpt_path ../../../models/PathNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

**Parameter Description**:

- `--test_rptrajs_path`: Path to test set
- `--inference_steps`: Diffusion sampling steps (1, 2, 4, 8, 16, 32, 64, 128)
- `--n_samples`: Number of samples to generate per reaction
- `--ckpt_path`: Model checkpoint path
- `--with_rp_coords`: Whether to use reactant and product coordinates as conditions

Path sampling writes to `./samples_{inference_steps}_{with_rp_coords}/` by default. Set `--save_dir` to choose another directory.

### TS Task Sampling

Batch generation of transition state structures from test set:

```bash
cd scripts/TS/RGD1-xtb_pretraining
python sample.py -i ctrl_sample.json \
    --test_rpgs_path ../../../datasets/TS/RGD1-XTB_test.rpgs \
    --inference_steps 128 \
    --n_samples 4 \
    --ckpt_path ../../../models/TSNet_on_RGD1-XTB.ckpt \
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
    --ckpt_path ../../../models/PathNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

The evaluation script outputs:

- Mean RMSD
- Total inference time

### TS Task Evaluation

```bash
cd scripts/TS/RGD1-xtb_pretraining
python eval.py -i ctrl_sample.json \
    --test_rpgs_path ../../../datasets/TS/RGD1-XTB_test.rpgs \
    --inference_steps 128 \
    --ckpt_path ../../../models/TSNet_on_RGD1-XTB.ckpt \
    --with_rp_coords True
```

Evaluation results include:

- Mean RMSD
- Median RMSD
- Total inference time

The TS fine-tuning evaluation scripts write per-reaction mean and minimum
RMSD to `TS_Sample_results_{inference_steps}_{with_rp_coords}.txt`.
Use `--save_dir ./eval_samples/` for these scripts to keep evaluation
structures separate from earlier sampling runs.

## Results Statistics

Generate the T1X samples before computing statistics. Use the same test
file in the same order for sampling and statistics. Both scripts resolve
`--output` relative to the working directory or accept an absolute filename.

### Path Task Statistics

Calculate RMSD between generated reaction paths and reference trajectories:

```bash
cd scripts/Path
(cd T1X_finetune && python sample.py -i ctrl_sample.json)
python statistic.py \
    --test_rptrajs_path ../../datasets/Path/t1x_test.rptrajs \
    --dir ./T1X_finetune/samples_128_True/ \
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
(cd T1X_finetune && python sample.py -i ctrl_sample.json)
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
cd examples/Path
bash path.sh
```

Generated results include:

- `{rxnid}_traj.xyz`: Generated reaction path trajectory
- `{rxnid}_r.xyz`: Reactant structure
- `{rxnid}_p.xyz`: Product structure

### TS Prediction

Supply aligned reactant and product XYZ files with corresponding atoms in the
same order. By default, TSNet uses both sets of 3D coordinates as conditions
(`--with_rp_coords True`). Set `--with_rp_coords False` to disable this
conditioning. Both XYZ files are still needed to infer connectivity, and
optimal transport still uses the reactant coordinates to align the initial noise.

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
    --with_rp_coords True \
    --rxnid rxn7
```

**Example Usage**:

```bash
cd examples/TS
bash ts.sh
```

Generated results include:

- `{rxnid}_ts.xyz`: Generated transition state structure candidates

Both shell examples write to `./output/` in the respective example directory.
They read the input files from `0/`. Prediction from endpoints alone has no
reference structure, so these examples skip reference files and RMSD.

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

Download the checkpoints from [Figshare](https://figshare.com/articles/journal_contribution/SOT-RM/33338826) or [Google Drive](https://drive.google.com/drive/folders/1tg799JSqdU61DrY6E3HFmYf9FyWyl8lS?usp=drive_link) and place the `.ckpt` files in `models/` under the project root.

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
│   │   ├── Halo8_finetune/
│   │   └── T1X_finetune/
│   └── TS/
│       ├── RGD1-xtb_pretraining/
│       ├── Halo8_finetune/
│       ├── T1X_2p3p4p_finetune/
│       ├── T1X_TMC_finetune/
│       └── T1X_finetune/
├── scts/                 # Core codebase
│   ├── data/             # Data processing modules
│   ├── models/           # Model definitions
│   └── util/             # Utility functions
├── setup.py              # Installation script
└── README.md             # This file
```

## Notes

1. Set `CUDA_VISIBLE_DEVICES` before starting Python to override the JSON value.
2. For larger runs, adjust `BATCH_SIZE` in the corresponding configuration according to GPU memory.
3. Use the same number of samples and trajectory frames for Path sampling and statistics.

## Citation

If you use this project, please cite the relevant paper.

## Contact

For questions, please contact: mingyuan.xu.sci@gmail.com
