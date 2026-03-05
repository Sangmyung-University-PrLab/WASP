import os
from pathlib import Path

import numpy as np
import pandas as pd
from dataset.feature_extraction import feature_extraction
# from dataset.mtf_feature_extraction import PreprocessingPipeline
from dataset.ts_feature_extraction import PreprocessingPipeline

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


def get_channels(type="movement"):
    channels = []
    if type == "movement":
        for task in ["Relaxed1", "Relaxed2", "RelaxedTask1", "RelaxedTask2", "StretchHold", "HoldWeight",
                     "DrinkGlas", "CrossArms", "TouchNose", "Entrainment1", "Entrainment2"]:
            for device_location in ["LeftWrist", "RightWrist"]:
                for sensor in ["Acceleration", "Rotation"]:
                    for axis in ["X", "Y", "Z"]:
                        channel = f"{task}_{sensor}_{device_location}_{axis}"
                        channels.append(channel)
    elif type == "questionnaire":
        channels = [f"NMS_{n:02d}" for n in range(1, 31)]
    return channels


def get_channel_name_part(ch_names, by="suffix", sep="_", pos=1):
    all_parts = []
    for idx, ch_name in enumerate(ch_names):
        ch_name_split = ch_name.split(sep)
        ch_name_part = sep.join(ch_name_split[pos:])
        if ch_name_part not in all_parts:
            all_parts.append(ch_name_part)
    return all_parts


def get_channel_idx(ch_names, name=None, remove=False):
    ch_idxs = []
    for idx, ch_name in enumerate(ch_names):
        if name in ch_name:
            ch_idxs.append(idx)
    return ch_idxs


def group_channels(data, ch_names, by="suffix", sep="_", pos=2):
    all_parts = get_channel_name_part(ch_names, by=by, sep=sep, pos=pos)
    new_data = []
    for part in all_parts:
        ch_idxs = get_channel_idx(ch_names, name=part, remove=False)
        new_data.append([data_point for n in ch_idxs for data_point in data[n]])
    return np.array(new_data)


def get_file_list(mode=None):
    file_list = pd.read_csv(dataset_root + "/file_list.csv")
    if mode == "pd_vs_hc":
        file_list = file_list.loc[(file_list["label"] == 0) | (file_list["label"] == 1)]
    elif mode == "pd_vs_dd":
        file_list = file_list.loc[(file_list["label"] == 1) | (file_list["label"] == 2)]
        file_list["label"].replace({1: 0, 2: 1}, inplace=True)
    elif mode == "all":
        pass
    return file_list


def get_dataset(type="movement", mode=None, channel_filter=None, feature_extraction=None, return_idxs=False):
    channels = pd.Series(get_channels(type))
    file_list = get_file_list(mode)
    y = file_list["label"].values
    print("Load dataset")
    subfolder = ""
    if type == "movement":
        subfolder = "movement/"
    elif type == "questionnaire":
        subfolder = "questionnaire/"
    x = []
    for idx, file_idx in enumerate(file_list["id"]):
        # Print progress
        if idx % 100 == 0:
            print(f"{idx + 1} / {len(file_list)}")
        if type == "movement":
            data = np.fromfile(f"{dataset_root}/{subfolder}{file_idx:03d}_ml.bin", dtype=np.float32).reshape((-1, 976))
        elif type == "questionnaire":
            data = np.fromfile(f"{dataset_root}/{subfolder}{file_idx:03d}_ml.bin", dtype=np.float32).reshape((30))
        if channel_filter is not None:
            channel_mask = channels.str.contains(channel_filter)
            data = data[channel_mask]
            new_channels = channels[channel_mask]
        else:
            new_channels = channels
        new_channels = new_channels.values
        if feature_extraction is not None:
            data = feature_extraction(data)
            n_feature_per_channel = data.shape[0] // len(new_channels)
            new_channels = np.repeat(new_channels, n_feature_per_channel)
        x.append(data)
    x = np.stack(x)
    if return_idxs:
        idxs = file_list.index.values
        return x, y, new_channels, idxs
    return x, y, new_channels



def get_experiment_data(experiment, return_idxs=False, args=None):
    file_list = get_file_list(mode=experiment["mode"])
    c = file_list["gender"].values
    subject_id = file_list["id"].values
    channel_filter = experiment["channel_filter"]
    if channel_filter == "Both":
        channel_filter = None
    feature = None
    if experiment["experiment"] == "a":
        feature = feature_extraction
    if experiment["experiment"] == "e":
        preprocessor = PreprocessingPipeline(image_size=args.image_size, device="cpu")
        feature = preprocessor.transform
    if return_idxs:
        x, y, channels, idxs = get_dataset(type=experiment["data"], mode=experiment["mode"],
                                           channel_filter=channel_filter, feature_extraction=feature,
                                           return_idxs=return_idxs)
        return x, y, c, channels, idxs
    x, y, channels = get_dataset(type=experiment["data"], mode=experiment["mode"], channel_filter=channel_filter,
                                 feature_extraction=feature)
    return x, y, c, channels, subject_id
