# utils.py
import os
from pathlib import Path

from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, precision_score, f1_score, balanced_accuracy_score
import numpy as np
import pandas as pd
from .sample_weight_pipeline import SampleWeightPipeline
from .sample_weighting import get_balanced_weights
import torch
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from .standardscaling3d import StandardScaler3D
from torch.nn.modules.module import Module

# Dataset directory
def _resolve_data_root():
    env_root = os.environ.get("WASP_DATA_ROOT")
    if env_root:
        return str(Path(env_root).expanduser().resolve())

    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "data",
        here.parents[1] / "data",
        here.parents[2] / "data",
        here.parents[3] / "data",
    ]
    for candidate in candidates:
        if (candidate / "file_list.csv").exists():
            return str(candidate)
    return str(candidates[-1])


dataset_root = _resolve_data_root()
file_list_name = "file_list.csv"

# Define the metrics that are reported
metrics = {
    "accuracy": accuracy_score, 
    "balanced_accuracy": balanced_accuracy_score,
    "f1": f1_score, 
    "precision": precision_score, 
    "recall": recall_score, 
    "roc_auc": roc_auc_score
}

# Outer CV: StratifiedKFold (outer CV에만 적용)
cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def print_scores(data, scores, to_console=True, to_file=True, file_name="score"):
    if to_console:
        print(f"Data size: {data.shape}")
        for key, item in scores.items():
            if len(item) > 1:
                print(f"{key}: {np.mean(item):.4f} +/- {np.std(item):.4f}")
            else:
                print(f"{key}: {item[0]:.4f}")
    if to_file:
        with open(f"{file_name}.txt", "w") as f:
            print(f"Data size: {data.shape}", file=f)
            for key, item in scores.items():
                if len(item) > 1:
                    print(f"{key}: {np.mean(item):.4f} +/- {np.std(item):.4f}", file=f)
                else:
                    print(f"{key}: {item[0]:.4f}", file=f)


def get_estimator(experiment, hyperparams, data_shape, idx, root, gridsearch=True, prefit=False):
    """
    Returns an estimator pipeline for experiments 'a', 'e', or 'd'.
    Supported classifiers: 'nn', 'nn_custom', 'cat'.

    Args:
      experiment: dict with keys:
        - experiment['experiment']: one of 'a', 'e', 'd'
        - experiment['classifier']: one of 'nn', 'nn_custom', 'cat'
      hyperparams: dict mapping classifier names to param grids or dicts
      data_shape: input shape tuple
      idx: fold index for checkpoint naming
      root: root path for outputs/checkpoints
      gridsearch: whether to wrap in GridSearchCV
      prefit: whether to load a prefit Saved model

    Returns:
      estimator or GridSearchCV-wrapped pipeline
    """
    # only support a, e, d
    if experiment['experiment'] not in ['a', 'e', 'd']:
        raise Exception("This estimator only supports experiments 'a', 'e', and 'd'.")

    # get params for this classifier
    params = hyperparams.get(experiment['classifier'], {})
    pipeline_elems = []

    # NN (skorch)
    if experiment['classifier'] == 'nn':
        # for both 'a' and 'e' and 'd', data_shape first element
        ds = data_shape[0]
        from ml.nn import get_nn
        from ml.prefit_classifier import PrefitClassifier
        from skorch.callbacks import Checkpoint
        cp = Checkpoint(dirname=f"{root}/out/cp_{experiment['exp_name']}/{idx:02d}")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        estimator = get_nn(ds, cp, device)
        if prefit:
            estimator = PrefitClassifier(
                prefit_cp=f"{root}/out/cp_{experiment['exp_name']}/{idx:02d}/params.pt",
                net=estimator
            )
        pipeline_elems = [
            ('scaler', StandardScaler()),
            ('clf', estimator)
        ]
        estimator = SampleWeightPipeline(pipeline_elems)

    # NN custom
    elif experiment['classifier'] == 'nn_custom':
        ds = data_shape[0]
        from ml.nn_custom import get_nn_custom
        from ml.prefit_classifier import PrefitClassifier
        from skorch.callbacks import Checkpoint
        cp = Checkpoint(dirname=f"{root}/out/cp_{experiment['exp_name']}/{idx:02d}")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        estimator = get_nn_custom(ds, cp, device)
        if prefit:
            estimator = PrefitClassifier(
                prefit_cp=f"{root}/out/cp_{experiment['exp_name']}/{idx:02d}/params.pt",
                net=estimator
            )
        # choose scaler based on experiment
        if experiment['experiment'] == 'e':
            pipeline_elems = [
                ('scaler', StandardScaler3D()),
                ('clf', estimator)
            ]
        else:  # 'a' or 'd'
            pipeline_elems = [
                ('scaler', StandardScaler()),
                ('clf', estimator)
            ]
        estimator = SampleWeightPipeline(pipeline_elems)

    # CatBoost support
    elif experiment['classifier'] == 'cat':
        from catboost import CatBoostClassifier
        pipeline_elems = [
            ('scaler', 'passthrough'),
            ('clf', CatBoostClassifier(random_state=42, verbose=False))
        ]
        estimator = SampleWeightPipeline(pipeline_elems)

    else:
        raise Exception("Unsupported classifier for experiments 'a', 'e', and 'cat'.")

    # Wrap in GridSearchCV if requested
    if gridsearch:
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        estimator = GridSearchCV(
            estimator,
            params,
            cv=inner_cv,
            scoring='balanced_accuracy',
            verbose=1
        )
    else:
        # directly set params
        estimator.set_params(**params)

    return estimator


class CutMixCrossEntropyLoss(Module):
    def __init__(self, size_average=True):
        super().__init__()
        self.size_average = size_average

    def forward(self, input, target):
        if len(target.size()) == 1:
            target = torch.nn.functional.one_hot(target, num_classes=input.size(-1))
            target = target.float().cuda()
        return cross_entropy(input, target, self.size_average)


def cross_entropy(input, target, size_average=True):
    """ Cross entropy that accepts soft targets
    Args:
         pred: predictions for neural network
         targets: targets, can be soft
         size_average: if false, sum is returned instead of mean

    Examples::

        input = torch.FloatTensor([[1.1, 2.8, 1.3], [1.1, 2.1, 4.8]])
        input = torch.autograd.Variable(out, requires_grad=True)

        target = torch.FloatTensor([[0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
        target = torch.autograd.Variable(y1)
        loss = cross_entropy(input, target)
        loss.backward()
    """
    logsoftmax = torch.nn.LogSoftmax(dim=1)
    if size_average:
        return torch.mean(torch.sum(-target * logsoftmax(input), dim=1))
    else:
        return torch.sum(torch.sum(-target * logsoftmax(input), dim=1))


def onehot(size, target):
    vec = torch.zeros(size, dtype=torch.float32)
    vec[target] = 1.
    return vec


def rand_bbox(size, lam):
    if len(size) == 4:
        W = size[2]
        H = size[3]
    elif len(size) == 3:
        W = size[1]
        H = size[2]
    else:
        raise Exception

    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

