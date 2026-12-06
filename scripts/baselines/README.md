# Baselines for the Segmentation of IHCs and SGNs

Other networks/methods have been evaluated on SGN and IHC crops to compare the proposed method to the state of the art and justify the development of said method.
Cellpose 3, Cellpose-SAM, micro-sam, and the distance U-Net were evaluated for both SGNs and IHCs.
Additionally, Stardist and Spiner (2D) were used for the SGN segmentation.
HCAT, a specialized tool for the segmentation of IHCs, was omitted because it is a purely 2D network and, therefore, does not fit the use case.

## Micro-sam

Follow [instructions](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html).

`micro-sam_finetune.py` fine-tunes micro-sam on the 2D training data of `create_2d_training_data_for_baselines.py`.
`export_micro_sam.py` exports a fine-tuned checkpoint to the file that `micro-sam-finetuned_apply_IHC.py` and `micro-sam-finetuned_apply_SGN.py` read.
`<trained_models>` is the `trained_models` folder of the cochlea-lightsheet project:
```
python export_micro_sam.py -c <trained_models>/IHC/cochlea_micro_sam_2026-07-28_micro-sam_ihc-v11_2d/best.pt \
    -o <trained_models>/IHC/cochlea_micro_sam_2026-07-28_micro-sam_ihc-v11_2d.pt
python export_micro_sam.py -c https://owncloud.gwdg.de/index.php/s/v8QBny7BOtwiHoM/download \
    -o <trained_models>/SGN/cochlea_micro-sam_sgn-v2_2d_2026-05-05.pt
```

## Cellpose-SAM

Instalation:
```
micromamba create --name cellpose-sam python=3.10
micromamba activate cellpose-sam
python -m pip install cellpose
python -m pip install cellpose --upgrade
```

The script is adapted from the [example Jupyter notebook online](https://github.com/MouseLand/cellpose/blob/main/notebooks/run_Cellpose-SAM.ipynb).

## Cellpose 3

Installation:
```
micromamba create --name cellpose3 python=3.10
micromamba activate cellpose3
python -m pip install cellpose==3.1.1.2
```

The script is adapted from the [example Jupyter notebook online](https://github.com/MouseLand/cellpose/blob/main/notebooks/run_cellpose3.ipynb).

## Spiner

The installation follows the instructions in the [Github repository](https://github.com/reubenrosenNCSU/cellannotation).
It is the 2D implementation of Spiner: **Sp**iral gangl**i**on **n**euron profil**er**
DOI: 10.1016/j.isci.2025.112929

## Stardist

Installation:
```
micromamba create -n stardist python=3.11 napari pyqt stardist-napari -y
micromamba activate stardist
python3.11 -m pip install 'tensorflow[and-cuda]'
python3.11 -m pip install stardist
python3.11 -m pip install 'numpy<2'
```

## Evaluation

`eval_baseline.py` scores the segmentations of all baselines against the annotations of the validation crops.
It prints the precision, recall, F1-score and run time of each baseline.
With `-o <folder>`, it also writes `SGN.json` and `IHC.json`.
The copies in `reproducibility/model_accuracy/` are the input of the figure scripts.
