#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python -u predict_TS.py -r 0/rxn7_r.xyz -p 0/rxn7_p.xyz --rxnid rxn7 \
    --ckpt_path ../../models/SOT-RM_TSNet.ckpt --save_dir ./output/ "$@"
