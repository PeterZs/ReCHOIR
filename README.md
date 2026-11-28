# ReCHOIR: Contact-guided Human Object Interaction Retargeting to Diverse Characters

![ReCHOIR teaser](asset/teaser.jpg)

Official implementation of **ReCHOIR: Contact-guided Human Object Interaction Retargeting to Diverse Characters**, presented at SIGGRAPH Asia 2026 (ACM Transactions on Graphics). \
**PAME** retargets human motion across characters with different skeletons. **ReCHOIR** builds on PAME and uses source object geometry and contact cues to retarget human and object motion together.

[![ACM Library](https://img.shields.io/badge/Paper-ACM-blue?logo=googlechrome&logoColor=white)](https://dl.acm.org/doi/10.1145/3842567)
[![Project Page](https://img.shields.io/badge/Project-Page-1F6FEB?logo=googlechrome&logoColor=white)](https://cherry-leki.github.io/projects/ReCHOIR/)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.10982)
[![YouTube](https://img.shields.io/badge/YouTube-Video-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=xJpY9CWKBas)

## ⚙️ Installation
Install the system dependency:
```bash
sudo apt-get install freeglut3-dev
```

Create and activate the conda environment:
```bash
conda create -n rechoir python=3.8
conda activate rechoir
```

Install Python dependencies:
```bash
bash install.sh
```

We checked our code in Python 3.8, PyTorch 2.3.0, and CUDA 11.8.





## 📦 Pretrained Models and Dataset
### Pretrained Models
The pretrained checkpoints are included in:
```text
result/
├── pame/
│   ├── config.yaml
│   ├── last_model.pt
│   └── ms_dict.pt
└── rechoir/
    ├── config.yaml
    ├── last_model.pt
    ├── ms_dict.pt
    └── obj_ms_dict.pt
```

### Dataset

Download the preprocessed dataset from [link](https://www.dropbox.com/scl/fo/g9g1wqg2ppsj98tnd9k8w/AAD50CFg4KfX4WJo-TPc3lQ?rlkey=gw1h9zjqg3sdkscawozl6h5gb&st=w2p7jscu&dl=0) and extract it under `data/`. If you are rebuilding the ReCHOIR contact conditions, place the optional BEHAVE and OMOMO contact-label CSVs alongside the training and test folders.

```text
data/ReCHOIR/
├── train/
│   ├── PAME/
│   └── ReCHOIR/
├── test/
│   ├── SAME/
│   ├── BEHAVE/
│   └── OMOMO/
├── behave_train_label.csv
├── behave_test_label.csv
├── omomo_train_label.csv
└── omomo_test_label.csv
```

The condition exporter matches clips by `DataName` and keeps contacts only for the joints listed in `InteractionJoint`.




## 🚀 Inference and visualization

Activate the `rechoir` environment and switch to `src/` from the repository root. Run the commands below from there.

```bash
cd src
```

**Common flags**

- **`--mi`** (default `-1`) — Source motion index. `0` selects the first source motion in `motion/processed/pair.txt`. `-1` selects all source motions.
- **`--ri`** (default `-1`) — Character index for the selected motion. `0` selects the source character. Target indices start at `1` in `pair.txt` order. `-1` selects all targets.
- **`--save_dir`** — Output directory. Defaults to `save_bvh/pame/` for PAME and `save_bvh/rechoir/` for ReCHOIR.
- **`--overwrite`** — Regenerate existing outputs. By default, existing files are reused.

Omit both `--mi` and `--ri` to export every source-to-target pair in the selected dataset.

### PAME
Retarget human motion with **PAME**.

```bash
python -m inference.save_out_pame \
  --model pame \
  --dataset ReCHOIR/test/SAME \
  --device cuda:0 \
  --mi 0 \
  --ri 1
```

| Output | Default path under `save_bvh/pame/` |
| --- | --- |
| Human motion (BVH) | `motion/bvh/result/<src_motion>_<tgt_char>.bvh` |

### ReCHOIR
Retarget human–object interactions with **ReCHOIR**.

```bash
python -m inference.save_out_rechoir \
  --model rechoir \
  --dataset ReCHOIR/test/OMOMO \
  --device cuda:0 \
  --mi 0 \
  --ri 1
```

| Output | Default path under `save_bvh/rechoir/` |
| --- | --- |
| Human motion (BVH) | `motion/bvh/result/<src_motion>_<tgt_char>.bvh` |
| Object motion (NPZ) | `obj/motion/processed/result/<src_motion>_<tgt_char>.bvh.npz` |
| Object mesh (when available) | `obj/mesh/<object_key>.obj` |
| Object points (fallback) | `obj/mesh/<object_key>.npz` |

The object key can include a dataset prefix, such as `omomo/clothesstand`.

### View exported motions

Both exporters name human motion files `<source_motion>_<target_character>.bvh`. The viewer automatically loads the matching `.bvh.npz` and mesh for ReCHOIR. You can also open a PAME BVH to inspect the human motion.

```bash
# PAME
python -m inference.view_saved_motion \
  save_bvh/pame/motion/bvh/result/Baseball_Pitching_Goblin_m.bvh

# ReCHOIR
python -m inference.view_saved_motion \
  save_bvh/rechoir/motion/bvh/result/sub16_clothesstand_008_Aj.bvh
```

Open the URL printed by viser to play the motion.
![Viser example](asset/viser_example.png)





## 📊 Evaluation

### PAME

```bash
python -m eval.eval_pame \
  --model pame \
  --dataset ReCHOIR/test/SAME \
  --device cuda:0
```
For batched evaluation, use `eval.eval_pame_batch` with the same arguments.

### ReCHOIR

```bash
python -m eval.eval_rechoir \
  --model rechoir \
  --dataset ReCHOIR/test/OMOMO \
  --device cuda:0

python -m eval.eval_rechoir \
  --model rechoir \
  --dataset ReCHOIR/test/BEHAVE \
  --device cuda:0
```

ReCHOIR reports human motion reconstruction, interaction semantics, and object motion plausibility metrics in the terminal.

## 🧠 Training from scratch

### PAME

The [PAME configuration](config/cfg_pame.yml) uses `data/ReCHOIR/train/PAME/motion/processed/`, including its `ms_dict.pt`.

```bash
python -m pame.train \
  --cfg cfg_pame \
  --exp pame_train \
  --device cuda:0
```

Checkpoints and TensorBoard logs are written to `result/pame_train/`.

### ReCHOIR

The [ReCHOIR configuration](config/cfg_rechoir.yml) uses `data/ReCHOIR/train/ReCHOIR/motion/processed/` and reads `obj_ms_dict.pt` from the split's `obj/motion/processed/` directory. Set `--pame pame_train` to initialize from the run above or use `--pame pame` for the pretrained checkpoint.

```bash
python -m rechoir.train \
  --cfg cfg_rechoir \
  --exp rechoir_train \
  --pame pame_train \
  --device cuda:0
```

Checkpoints and TensorBoard logs are written to `result/rechoir_train/`.

## 🛠️ Data preprocessing

The motion preprocessing and retargeting scripts build on [SAME](https://github.com/sunny-Codes/SAME#1-data-preprocess).

### Prepare paired BVHs

Set the dataset paths in each script, then run the commands below from `src/preprocess/mb/` using Autodesk MotionBuilder's Python environment (`pyfbsdk`).

```bash
# (Optional) Run the preparation scripts as needed
python convert_fbx2bvh.py
python import_tpose.py
python gen_jointpos.py
```

- `convert_fbx2bvh.py` converts source motions from FBX to BVH.
- `import_tpose.py` inserts a T-pose at the start of each source BVH for alignment.
- `gen_jointpos.py` exports target skeleton offsets to `character/joint_pos/<character_name>.txt`.

Place the source clips in subfolders of `motion/bvh/` and the target skeleton offsets in `character/joint_pos/`. Run the retargeter to write target BVHs to `motion/bvh/result/` and both `pair.txt` and `character.txt` to `motion/bvh/`.

```bash
python mobu_retarget_folders.py
```

Use a working copy of the dataset. The T-pose script edits BVHs in place, and the retargeter clears `motion/bvh/result/` before exporting.


### Build processed training data

Activate the `rechoir` environment and switch to `src/` from the repository root.

```bash
cd src
```

**Common flags**

- **`--data`** — Dataset directory, either an absolute path or relative to the repository's `data/` directory.
- **`--train`** — Write normalization statistics for a training split. Omit this flag for evaluation splits.

#### PAME

```bash
python -m preprocess.hm_dataset.align_human_data \
  --data ReCHOIR/train/PAME \
  --train
```

The aligner writes human motion NPZ files and `pair.txt` to `motion/processed/`. With `--train`, it also writes `ms_dict.pt` there.

#### ReCHOIR

In addition to the paired BVHs, place the source object motions under `obj/motion/raw/` and the OBJ meshes under `obj/mesh/`.

```bash
python -m preprocess.hoi_dataset.align_hoi_data \
  --data ReCHOIR/train/ReCHOIR \
  --train

python -m preprocess.hoi_dataset.export_hoi_condition \
  --data ReCHOIR/train/ReCHOIR \
  --train
```

- `align_hoi_data` writes processed human motions to `motion/processed/` and aligned object motions to `obj/motion/align/`. With `--train`, it writes `ms_dict.pt` to `motion/processed/`.
- `export_hoi_condition` writes object motions and contact conditions to `obj/motion/processed/` and sampled mesh points to `obj/mesh/`. With `--train`, it writes `obj_ms_dict.pt` to `obj/motion/processed/`.


### Inspect processed data

```bash
python -m preprocess.view_processed_data \
  --data ReCHOIR/test/OMOMO
```

Open the URL printed by viser to browse the processed motions. Use the control panel to select a dataset, motion, and character. For HOI clips, **Show contacts** displays active contacts as spheres. If a target has no object track, the viewer displays the source object motion and contacts. Omit `--data` to browse all processed splits under `data/ReCHOIR/`.

## 🙏 Acknowledgements

- ReCHOIR builds on the [SAME](https://github.com/sunny-Codes/SAME) codebase, including its human motion model implementation and utilities for preprocessing and retargeting. 
- We used [InterAct](https://github.com/wzyabcas/InterAct)'s data processing code as a reference for converting canonical human–object interaction sequences into human motion in BVH format and corresponding object motion tracks. 

## 📜 Citation

```bibtex
@article{kim2026rechoir,
  author    = {Kim, Chaelin and Hong, Seokhyeon and Yun, Kwan and Choi, Soojin and Jang, Inseo and Noh, Junyong},
  title     = {{ReCHOIR}: Contact-guided Human Object Interaction Retargeting to Diverse Characters},
  journal   = {ACM Transactions on Graphics},
  year      = {2026},
  volume    = {45},
  number    = {6},
  articleno = {261},
  doi       = {10.1145/3842567}
}
```
