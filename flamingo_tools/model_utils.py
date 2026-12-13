"""Utility functionality for downloading CochleaNet models.
"""

import argparse
import importlib
import os
import tempfile
import warnings
from typing import Dict, Optional, Sequence, Union

import pooch
import torch
from torch_em.util import load_model
from .file_utils import get_cache_dir

_UNET3D_KWARGS = {
    "in_channels": 1,
    "out_channels": 3,
    "depth": 4,
    "initial_features": 32,
    "gain": 2,
    "final_activation": "Sigmoid",
}

_ANISOTROPIC_UNET_KWARGS = {
    "in_channels": 1,
    "scale_factors": [[1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
    "initial_features": 32,
    "gain": 2,
    "anisotropic_kernel": False,
}

# The CochleaNet models on BioImage.IO. The sha256 is the hash of the 'pytorch_state_dict' weights.
# The model class and the model kwargs give the architecture of these weights.
MODELS = {
    "SGN": {
        "bioimageio_id": "knowledgeable-mouse",
        "version": "v0",
        "sha256": "fb25affdbf7b05d9ea02458e44125866ceb93dadcc35389ae7d2c7c368887f52",
        "model_class": "torch_em.model.unet.UNet3d",
        "model_kwargs": _UNET3D_KWARGS,
    },
    "IHC": {
        "bioimageio_id": "content-fish",
        "version": "v0",
        "sha256": "8c345996ea30256eb479553b0121a4f2ea978d11b596c19477881b67f8174a09",
        "model_class": "torch_em.model.unet.UNet3d",
        "model_kwargs": _UNET3D_KWARGS,
    },
    "Synapses": {
        "bioimageio_id": "loyal-ant",
        "version": "v0",
        "sha256": "37c435e34665df08b67673835f5fa0e69388d99fe3a46717f5d052a19a749856",
        "model_class": "torch_em.model.unet.AnisotropicUNet",
        "model_kwargs": {**_ANISOTROPIC_UNET_KWARGS, "out_channels": 1, "final_activation": None},
    },
    "SGN-lowres": {
        "bioimageio_id": "nervous-shark",
        "version": "v0",
        "sha256": "2fe193929460a5933550b087c8221950fb92fcf313bb695d94e7c40fed7c0e17",
        "model_class": "torch_em.model.unet.AnisotropicUNet",
        "model_kwargs": {**_ANISOTROPIC_UNET_KWARGS, "out_channels": 3, "final_activation": "Sigmoid"},
    },
    "IHC-lowres": {
        "bioimageio_id": "confused-cow",
        "version": "v0",
        "sha256": "77785144b839af15f95f2542946f04fab86061dd793a76798fdd8169eee60014",
        "model_class": "torch_em.model.unet.UNet3d",
        "model_kwargs": _UNET3D_KWARGS,
    },
}

BIOIMAGEIO_FILE_URL = (
    "https://hypha.aicell.io/bioimage-io/artifacts/{bioimageio_id}/files/{file_name}?version={version}"
)


def get_model_url(model_type: str, file_name: str = "weights.pt") -> str:
    """Get the BioImage.IO download URL for a file of a pretrained model.

    Args:
        model_type: The model type.
        file_name: The file of the BioImage.IO model, for example 'weights.pt' or 'rdf.yaml'.

    Returns:
        The download URL.
    """
    model = _get_model_spec(model_type)
    return BIOIMAGEIO_FILE_URL.format(
        bioimageio_id=model["bioimageio_id"], file_name=file_name, version=model["version"]
    )


def _get_model_spec(model_type):
    if model_type not in MODELS:
        raise ValueError(f"Invalid model: {model_type}. Choose one of {list(MODELS.keys())}.")
    return MODELS[model_type]


def _build_model(model_class_path, model_kwargs):
    module_path, class_name = model_class_path.rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_path), class_name)
    return model_class(**model_kwargs)


def _create_model(model_type):
    model = _get_model_spec(model_type)
    return _build_model(model["model_class"], model["model_kwargs"])


def _make_checkpoint(model_class_path, model_kwargs, model_state):
    return {"init": {"model_class": model_class_path, "model_kwargs": model_kwargs}, "model_state": model_state}


def _model_from_checkpoint(checkpoint):
    model = _build_model(checkpoint["init"]["model_class"], checkpoint["init"]["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"])
    return model


def _class_path(model):
    return f"{type(model).__module__}.{type(model).__qualname__}"


def load_model_from_path(
    model_path: str, device: Optional[Union[str, torch.device]] = None
) -> torch.nn.Module:
    """Load a model from a torch_em checkpoint folder or from a model file.

    The model file can be a file of 'export_model', a torch_em trainer checkpoint, or a pickled model.
    Unpickling skips the constructor, so a pickled model misses the attributes that a newer torch_em version
    sets in the constructor. Thus a pickled model with 'init_kwargs', such as a torch_em U-Net, is created
    again with its constructor and gets the pickled weights.

    A folder loads its 'best.pt'. If this file is no trainer checkpoint (no 'train_loader_kwargs' in 'init'), for
    example an ensemble of 'export_ensemble' in a model folder of the production jobs, the folder loads like the
    model file.

    Args:
        model_path: The path of the checkpoint folder or of the model file.
        device: The device of the model. If None, a model file loads on the CPU, so that a file saved on a GPU
            also loads on a node without CUDA.

    Returns:
        The model.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if os.path.isdir(model_path):
            file_path = os.path.join(model_path, "best.pt")
            obj = torch.load(file_path, weights_only=False, map_location="cpu" if device is None else device)
            # torch_em builds a trainer from a checkpoint folder, and the trainer needs its loader arguments.
            if isinstance(obj, dict) and "train_loader_kwargs" in obj.get("init", {}):
                return load_model(model_path, device=device)
        else:
            obj = torch.load(model_path, weights_only=False, map_location="cpu" if device is None else device)
    if isinstance(obj, dict) and "model_state" in obj:
        model = _model_from_checkpoint(obj)
    elif isinstance(obj, torch.nn.Module) and hasattr(obj, "init_kwargs"):
        model = _model_from_checkpoint(_make_checkpoint(_class_path(obj), obj.init_kwargs, obj.state_dict()))
        model.train(obj.training)
    else:
        return obj
    return model if device is None else model.to(device)


def model_out_channels(model_path: str) -> int:
    """Return the number of output channels of a model file or trainer checkpoint."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model_state" in obj:
        model_kwargs = obj["init"]["model_kwargs"]
        # A MeanEnsemble keeps the arguments of its members under 'model_kwargs'.
        model_kwargs = model_kwargs.get("model_kwargs", model_kwargs)
        return model_kwargs.get("out_channels", 1)
    return obj.state_dict()["out_conv.bias"].shape[0]


def export_model(model_path: str, output_path: str) -> None:
    """Export a model to a file with only its architecture and its weights.

    The file holds the import path of the model class, the arguments of its constructor, and the weights on the
    CPU. It holds no optimizer state and no training data. Each loader must create the model with its constructor,
    so the file stays valid when a new torch_em version sets a new attribute in the constructor. A pickled model
    (torch.save(model)) gets this repair only in 'load_model_from_path', and it needs each class of its module
    tree at the same import path.

    Args:
        model_path: The path of a torch_em checkpoint folder, a trainer checkpoint file, or a model file.
        output_path: The path of the exported file.
    """
    model = load_model_from_path(model_path, device="cpu")
    torch.save(_make_checkpoint(_class_path(model), _init_kwargs(model), model.state_dict()), output_path)


def _init_kwargs(model):
    model_kwargs = getattr(model, "init_kwargs", None)
    if model_kwargs is None:
        raise ValueError(
            f"The model {type(model).__name__} has no 'init_kwargs', so its constructor cannot be called again."
        )
    return model_kwargs


class MeanEnsemble(torch.nn.Module):
    """A model that returns the mean output of members with the same architecture.

    Every member gets the same input, so the output equals the mean of the separate predictions of the members.

    Args:
        model_class: The import path of the class of the members.
        model_kwargs: The arguments of the constructor of each member.
        n_members: The number of members.
    """
    def __init__(self, model_class: str, model_kwargs: Dict, n_members: int):
        super().__init__()
        if n_members < 1:
            raise ValueError(f"An ensemble needs at least one member, got {n_members}.")
        self.init_kwargs = {"model_class": model_class, "model_kwargs": model_kwargs, "n_members": n_members}
        self.members = torch.nn.ModuleList([_build_model(model_class, model_kwargs) for _ in range(n_members)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.members[0](x)
        for member in self.members[1:]:
            output = output + member(x)
        return output / len(self.members)


def export_ensemble(model_paths: Sequence[str], output_path: str) -> None:
    """Export models with the same architecture to one file of a 'MeanEnsemble'.

    The file has the format of 'export_model', so 'load_model_from_path' loads the ensemble like a single model.

    Args:
        model_paths: The paths of the members: torch_em checkpoint folders, trainer checkpoint files or model files.
        output_path: The path of the exported file.
    """
    members = [load_model_from_path(path, device="cpu") for path in model_paths]
    if not members:
        raise ValueError("An ensemble needs at least one member.")
    model_class, model_kwargs = _class_path(members[0]), _init_kwargs(members[0])
    for path, member in zip(model_paths[1:], members[1:]):
        if (_class_path(member), _init_kwargs(member)) != (model_class, model_kwargs):
            raise ValueError(f"The architecture of {path} differs from the one of {model_paths[0]}.")

    ensemble = MeanEnsemble(model_class, model_kwargs, len(members))
    for target, member in zip(ensemble.members, members):
        target.load_state_dict(member.state_dict())
    torch.save(_make_checkpoint(_class_path(ensemble), ensemble.init_kwargs, ensemble.state_dict()), output_path)


def _get_default_device():
    # Check that we're in CI and use the CPU if we are.
    # Otherwise the tests may run out of memory on MAC if MPS is used.
    if os.getenv("GITHUB_ACTIONS") == "true":
        return "cpu"
    # Use cuda enabled gpu if it's available.
    if torch.cuda.is_available():
        device = "cuda"
    # As second priority use mps.
    # See https://pytorch.org/docs/stable/notes/mps.html for details
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = "mps"
    # Use the CPU as fallback.
    else:
        device = "cpu"
    return device


def get_device(device: Optional[Union[str, torch.device]] = None) -> Union[str, torch.device]:
    """Get the torch device.

    If no device is passed the default device for your system is used.
    Else it will be checked if the device you have passed is supported.

    Args:
        device: The input device.

    Returns:
        The device.
    """
    if device is None or device == "auto":
        device = _get_default_device()
    else:
        device_type = device if isinstance(device, str) else device.type
        if device_type.lower() == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA backend is not available.")
        elif device_type.lower() == "mps":
            if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
                raise RuntimeError("PyTorch MPS backend is not available or is not built correctly.")
        elif device_type.lower() == "cpu":
            pass  # cpu is always available
        else:
            raise RuntimeError(f"Unsupported device: {device}. Please choose from 'cpu', 'cuda', or 'mps'.")
    return device


def get_model_path(model_type: str) -> str:
    """Get the local path to a pretrained model.

    The first call downloads the model weights from BioImage.IO. It saves the weights together with the
    model architecture as a torch_em checkpoint in the model directory of the CochleaNet cache.

    Args:
        model_type: The model type.

    Returns:
        The local path to the model checkpoint.
    """
    model = _get_model_spec(model_type)
    model_dir = os.path.join(get_cache_dir(), "models")
    checkpoint_path = os.path.join(model_dir, f"{model_type}-{model['bioimageio_id']}-{model['version']}.pt")
    if os.path.exists(checkpoint_path):
        return checkpoint_path

    os.makedirs(model_dir, exist_ok=True)
    # Download to a separate directory for each call, so that parallel jobs do not share a partial download.
    with tempfile.TemporaryDirectory(dir=model_dir) as download_dir:
        weights_path = pooch.retrieve(
            get_model_url(model_type), known_hash=f"sha256:{model['sha256']}",
            fname="weights.pt", path=download_dir,
        )
        checkpoint = _make_checkpoint(
            model["model_class"], model["model_kwargs"],
            torch.load(weights_path, map_location="cpu", weights_only=True),
        )
        tmp_checkpoint_path = os.path.join(download_dir, "checkpoint.pt")
        torch.save(checkpoint, tmp_checkpoint_path)
        os.replace(tmp_checkpoint_path, checkpoint_path)
    return checkpoint_path


def get_model(model_type: str, device: Optional[Union[str, torch.device]] = None) -> torch.nn.Module:
    """Get the model for a specific segmentation type.

    Args:
        model_type: The model for one of the following segmentation or detection tasks:
            'SGN', 'IHC', 'Synapses', 'SGN-lowres', 'IHC-lowres'.
        device: The device to use.

    Returns:
        The model.
    """
    if device is None:
        device = get_device(device)
    checkpoint = torch.load(get_model_path(model_type), map_location="cpu", weights_only=True)
    model = _create_model(model_type)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    return model


def get_default_segmentation_settings(model_type: str) -> Dict[str, Union[str, float]]:
    """Get the default settings for instance segmentation post-processing for a given model.

    Args:
        model_type: The model. One of 'SGN', 'SGN-lowres', 'IHC', 'IHC-lowres'.

    Returns:
        Dictionary with the default segmentation settings.
    """
    all_default_kwargs = {
        # The values of SGN_v2, the BioImage.IO SGN model.
        "SGN": {
            "center_distance_threshold": 0.4,
            "boundary_distance_threshold": 0.5,
            "fg_threshold": 0.5,
            "distance_smoothing": 0.0,
            "seg_class": "sgn",
        },
        "SGN-lowres": {
            "center_distance_threshold": None,
            "boundary_distance_threshold": 0.5,
            "fg_threshold": 0.5,
            "distance_smoothing": 0.0,
            "seg_class": "sgn_low",
        },
        # The grid search result of IHC_v11, the BioImage.IO IHC model (best_best_params.json of the checkpoint).
        "IHC": {
            "center_distance_threshold": 0.7,
            "boundary_distance_threshold": 0.6,
            "fg_threshold": 0.5,
            "distance_smoothing": 1.0,
            "seg_class": "ihc",
        },
        "IHC-lowres": {
            "center_distance_threshold": 0.5,
            "boundary_distance_threshold": 0.6,
            "fg_threshold": 0.5,
            "distance_smoothing": 0.6,
            "seg_class": "ihc_low",
        },
    }
    if model_type not in all_default_kwargs:
        raise ValueError(f"Invalid model: {model_type}. Choose one of {list(all_default_kwargs.keys())}.")
    default_kwargs = all_default_kwargs[model_type]
    return default_kwargs


def get_default_detection_settings(model_type: str) -> Dict[str, Union[int, float]]:
    """Get the default settings for the peak detection of a given detection model.

    Args:
        model_type: The model. Only 'Synapses'.

    Returns:
        Dictionary with the threshold and the min_distance of the peak detection.
    """
    all_default_kwargs = {
        # Every v11 seed and v3, the BioImage.IO model, select min_distance 1 on the consensus
        # validation crops. Their selected thresholds disagree, so 0.5 stays (2026-10-28, see
        # "The v11 decision rules" in doc/synapse_models.md).
        "Synapses": {"threshold": 0.5, "min_distance": 1},
    }
    if model_type not in all_default_kwargs:
        raise ValueError(f"Invalid model: {model_type}. Choose one of {list(all_default_kwargs.keys())}.")
    return all_default_kwargs[model_type]


def get_default_tiling() -> Dict[str, Dict[str, int]]:
    """Determine the tile shape and halo depending on the available VRAM.

    Returns:
        The default tiling settings for the available computational resources.
    """
    if torch.cuda.is_available():
        # The default halo size.
        halo = {"x": 64, "y": 64, "z": 16}

        # Determine the GPU RAM and derive a suitable tiling.
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9

        if vram >= 80:
            tile = {"x": 640, "y": 640, "z": 80}
        elif vram >= 40:
            tile = {"x": 512, "y": 512, "z": 64}
        elif vram >= 20:
            tile = {"x": 352, "y": 352, "z": 48}
        elif vram >= 10:
            tile = {"x": 256, "y": 256, "z": 32}
            halo = {"x": 64, "y": 64, "z": 8}  # Choose a smaller halo in z.
        else:
            raise NotImplementedError(f"Infererence with a GPU with {vram} GB VRAM is not supported.")

        tiling = {"tile": tile, "halo": halo}
        print(f"Determined tile size for CUDA: {tiling}")

    elif torch.backends.mps.is_available():  # Check for Apple Silicon (MPS)
        tile = {"x": 256, "y": 256, "z": 16}
        halo = {"x": 16, "y": 16, "z": 4}
        tiling = {"tile": tile, "halo": halo}
        print(f"Determined tile size for MPS: {tiling}")

    else:
        tiling = {
            "tile": {"x": 64, "y": 64, "z": 64},
            "halo": {"x": 32, "y": 32, "z": 16},
        }
        print(f"Determining default tiling for CPU: {tiling}")

    return tiling


def download_model():
    """Download pre-trained CochleaNet models to the local cache.

    Use this in environments where internet access is not available at inference time
    (e.g. restricted HPC compute nodes). Run on a login node before submitting jobs.
    """
    all_models = list(MODELS.keys())

    parser = argparse.ArgumentParser(
        description="Download pre-trained CochleaNet models to the local cache. "
        "Run this on a machine with internet access before using 'flamingo_tools.run_segmentation' "
        "or 'flamingo_tools.run_detection' on a node without internet access."
    )
    parser.add_argument(
        "-m", "--model_type", nargs="+", choices=all_models, default=None,
        help=f"The model(s) to download. Choose one or more of {all_models}. "
        "Downloads all models if not specified.",
    )
    args = parser.parse_args()

    model_types = args.model_type if args.model_type is not None else all_models
    for model_type in model_types:
        print(f"Downloading '{model_type}'...")
        model_path = get_model_path(model_type)
        print(f"  -> cached at: {model_path}")
