# 3D U-Net Training for Cochlea Data

This folder contains the scripts for training a 3D U-Net for cell segmentation in the cochlea data:
- `check_training_data.py`, which visualizes the training data and annotations in napari.
- `train_distance_unet.py`, which trains the 3D U-Net.
- `train_micro_sam.py`, which fine-tunes a micro-sam model on the data.
- `train_mean_teacher.py`, which adapts a trained U-Net to a new domain or trains it semi-supervised, see [Mean-teacher training](#mean-teacher-training).

The other scripts prepare and export training data:
- `ihc_training_crops.py` writes the crop positions of the IHC training crops to `reproducibility/training_crops/`.
- `filter_annotations.py` removes small instances and small disconnected pieces of instances from annotations.
- `2026-11_finalize_ihc_training_data.py`, `2026-12_ihc_training_data_pelcofhc.py`, `2026-12_build_ihc_training_data_v12.py` and `2026-12_build_synapse_training_data_v12.py` build the training data sets of the same name. Each script records the steps of its data set.
- `export_training_data.py` exports the training data of the published models.

`check_training_data.py`, `train_distance_unet.py` and `train_micro_sam.py` accept the argument `-i /path/to/data`, to specify the root folder with the training data. For example, run `python train_distance_unet.py -i /path/to/data` for training. The scripts will consider all tif files in the sub-folders of the root folder for training.
They will load the **image data** according to the following rules:
- Files with the ending `_annotations.tif` or `_cp_masks.tif` will not be considered as image data.
- The other files will be considered as image data, if a corresponding file with ending `_annotations.tif` can be found. If it cannot be found the file will be excluded; the scripts will print the name of all files being excluded.

The training scripts select the train and validation crops with these rules:
- If the root has the folders `train` and `val`, these folders are the split.
- If the root has no such folders, the scripts split the crops at random: 85% train, 15% validation (`random_state` 42).
- With `--separate_folders` (folders `images` and `labels`), the random split is stratified by the sub-folders.

`train_distance_unet.py` writes the split to `split.json` in the checkpoint folder.
Up to `IHC_v11`, the training used the random split, also for roots with the folders `train` and `val`.

The training script will save the trained model in `checkpoints/cochlea_distance_unet_<CURRENT_DATE>`, e.g. `checkpoints/cochlea_distance_unet_20250115`.
For further options for the scripts run `python check_training_data.py -h` / `python train_distance_unet.py -h`.

The script `train_micro_sam.py` works similar to the U-Net training script. It saves the finetuned model for annotation with `micro_sam` to `checkpoints/cochlea_micro_sam_<CURRENT_DATE>`.

## Mean-teacher training

`train_mean_teacher.py` trains with `flamingo_tools.training.mean_teacher_training`:
- Unsupervised domain adaptation: give the unlabeled tifs of the target domain and the source model.
- Semi-supervised learning: give the unlabeled tifs and annotated crops, without a source model.

No released model comes from this training. The runs of 2025 had one script each. These commands repeat them.
`<data>` is the cochlea-lightsheet project folder. The former scripts took the domain validation tifs from an unsorted file list.
The script sorts the list, so the validation tif of a run without `--domain_val` can differ from the former run.

```bash
# SGN, sample preparation comparison (sgn_domain_adaptation.py)
CROPS=<data>/LS_sampleprepcomparison_crops
python train_mean_teacher.py --name sgn-adapted-model \
    --domain_train $CROPS/fHC $CROPS/iDISCO $CROPS/microwave-fHC $CROPS/microwave-iDISCO \
    --source_checkpoint <data>/trained_models/SGN/cochlea_distance_unet_SGN_March2025Model

# SGN, gerbil CR (sgn_domain_adaptation_gerbil_CR.py)
DOMAIN=<data>/training_data/SGN/2025-06-SGN_domain_gerbil_CR
python train_mean_teacher.py --name sgn-adapted-model_gerbil_CR \
    --domain_train $DOMAIN/train --domain_val $DOMAIN/val \
    --source_checkpoint <data>/trained_models/SGN/v2_cochlea_distance_unet_SGN_supervised_2025-05-27

# SGN, gerbil PV of G_LR_000233_R (sgn_domain_adaptation_gerbil_PV.py)
DOMAIN=<data>/training_data/SGN/2025-09-SGN_domain_gerbil_GLR233R
python train_mean_teacher.py --name sgn-adapted-model_GLR233R_PV \
    --domain_train $DOMAIN/train --domain_val $DOMAIN/val \
    --source_checkpoint <data>/trained_models/SGN/v2_cochlea_distance_unet_SGN_supervised_2025-05-27

# IHC, mouse CR (ihc_domain_adaptation_mouse_CR.py)
DOMAIN=<data>/training_data/IHC/2025-08-IHC_domain_CR
python train_mean_teacher.py --name ihc-adapted-model_M215R_CR \
    --domain_train $DOMAIN/train --domain_val $DOMAIN/val \
    --source_checkpoint <data>/trained_models/IHC/v4_cochlea_distance_unet_IHC_supervised_2025-07-14

# SGN, semi-supervised (sgn_semi_supervised.py)
ROOT=<data>/training_data/SGN/2025-05_semi-supervised
python train_mean_teacher.py --name SGN_semi-supervised \
    --domain_train $ROOT/domain \
    --supervised_train $ROOT/annotated_2025-02 $ROOT/annotated_2025-05 $ROOT/empty_2025-02 $ROOT/empty_2025-05 \
    --supervised_val $ROOT/val_data \
    --batch_size 20 --n_iterations 100000

# IHC, semi-supervised (ihc_semi_supervised.py)
ROOT=<data>/training_data/IHC/2025-05-IHC_semi-supervised
python train_mean_teacher.py --name IHC_semi-supervised_2025-05-22 \
    --domain_train $ROOT/domain_Aleyna $ROOT/domain_Lennart --n_domain_val 2 \
    --supervised_train $ROOT/annotated_train $ROOT/empty --supervised_val $ROOT/annotated_val \
    --n_iterations 100000
```

The training writes the checkpoint to `checkpoints/<name>`. To export the teacher model of a checkpoint, run `python train_mean_teacher.py --name <name> --export_path <path>`.
