import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
import torch.nn as nn
import kornia.augmentation as K
from sklearn.model_selection import StratifiedKFold
import random

from dataset.utils import get_experiment_data

# Dataset directory (필요에 따라 경로 수정)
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


class RandomJigsaw:
    def __init__(self, grid_size=3):
        """
        grid_size: 이미지를 grid_size x grid_size 타일로 분할하여 섞습니다.
        예를 들어 grid_size=3이면 3x3=9개의 타일로 분할.
        """
        self.grid_size = grid_size

    def __call__(self, image):
        """
        image: torch.Tensor 또는 numpy.ndarray, shape (C, H, W)
        반환: jigsaw가 적용된 이미지, shape (C, H, W)
        """
        # numpy array라면 torch.Tensor로 변환
        if not isinstance(image, torch.Tensor):
            image = torch.tensor(image, dtype=torch.float32)
        
        C, H, W = image.shape
        tile_H = H // self.grid_size
        tile_W = W // self.grid_size

        # 타일 분할: 리스트에 타일들을 저장
        tiles = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                tile = image[:, i * tile_H:(i + 1) * tile_H, j * tile_W:(j + 1) * tile_W]
                tiles.append(tile)
                
        # 타일을 무작위로 섞습니다.
        random.shuffle(tiles)
        
        # 섞인 타일들을 다시 이미지로 재조립
        new_rows = []
        for i in range(self.grid_size):
            row_tiles = tiles[i * self.grid_size:(i + 1) * self.grid_size]
            row = torch.cat(row_tiles, dim=2)  # 가로 방향 concat
            new_rows.append(row)
        jigsawed = torch.cat(new_rows, dim=1)  # 세로 방향 concat
        return jigsawed


# class RandomGridMask(nn.Module):
#     def __init__(self, p=1.0, d_min=50, d_max=100, ratio=0.6, rotate=0):
#         """
#         p: GridMask 적용 확률
#         d_min, d_max: grid 간격의 최소/최대 값
#         ratio: 마스킹 비율 (0~1 사이), d * ratio 만큼의 영역을 마스킹합니다.
#         rotate: 회전 각도 (현재는 0으로 두어 회전 없이 적용)
#         """
#         super(RandomGridMask, self).__init__()
#         self.p = p
#         self.d_min = d_min
#         self.d_max = d_max
#         self.ratio = ratio
#         self.rotate = rotate

#     def forward(self, x):
#         """
#         x: torch.Tensor, shape (B, C, H, W)
#         반환: GridMask가 적용된 텐서, 같은 shape
#         - 각 grid cell 내부 영역은 0, 그 외는 1
#         """
#         # numpy array라면 torch.Tensor로 변환
#         if not isinstance(x, torch.Tensor):
#             x = torch.tensor(x, dtype=torch.float32)    
        
#         if not self.training or random.random() > self.p:
#             return x
#         B, C, H, W = x.size()
#         device = x.device
#         # grid 간격 d를 d_min과 d_max 사이에서 랜덤 선택
#         d = random.randint(self.d_min, self.d_max)
#         # 마스킹할 영역의 크기
#         l = int(d * self.ratio)
#         # 초기 마스크: 모두 1로 채워진 텐서 (B, H, W)
#         mask = torch.ones((B, H, W), device=device)
#         for i in range(B):
#             # 각 샘플마다 랜덤 오프셋 생성
#             offset_x = random.randint(0, d)
#             offset_y = random.randint(0, d)
#             # grid cell의 시작 좌표를 순회
#             for y in range(offset_y, H, d):
#                 for x_coord in range(offset_x, W, d):
#                     y1 = y
#                     y2 = min(y + l, H)
#                     x1 = x_coord
#                     x2 = min(x_coord + l, W)
#                     mask[i, y1:y2, x1:x2] = 0
#         mask = mask.unsqueeze(1).expand(B, C, H, W)
#         return x * mask

# mtfv4_5: fail
# class AugmentationTransform:
#     def __init__(self, image_size=224, use_augmentation=True):
#         """
#         image_size: 최종 이미지 크기 (예: 224)
#         use_augmentation: 증강 활성화 여부 (True/False)
#         """
#         self.use_augmentation = use_augmentation
#         if self.use_augmentation:
#             # CutMix 증강 모듈 (Kornia의 RandomCutMixV2는 배치 단위 입력을 받습니다.)
#             self.cutmix = K.RandomCutMixV2(
#                 p=1,            # CutMix 반드시 적용
#                 same_on_batch=False  # 배치 내 각 이미지에 대해 개별 적용
#             )
#             # Jigsaw 증강 모듈 (커스텀 구현)
#             self.jigsaw = RandomJigsaw(grid_size=2)
#             # GridMask 증강 모듈 (사용자 정의 구현)
#             self.gridmask = RandomGridMask(p=1.0, d_min=3, d_max=10, ratio=0.4, rotate=0)
#         else:
#             self.cutmix = None
#             self.jigsaw = None
#             self.gridmask = None

#     def __call__(self, sample):
#         """
#         sample: torch.Tensor, shape (11, 3, 224, 224) – 하나의 샘플 내 여러 이미지 (예: 11개 태스크)
#         반환: 증강이 적용된 sample (동일한 shape)
        
#         - use_augmentation이 True이면, 세 가지 증강(CutMix, Jigsaw, GridMask) 중 하나를 무작위로 적용합니다.
#         """
#         if self.use_augmentation:
#             r = random.random()
#             if r < 0.33:
#                 # CutMix 적용: RandomCutMixV2는 배치 입력을 받고 (augmented, lam)을 반환합니다.
#                 augmented = self.cutmix(sample)
#                 # 만약 augmented의 shape가 (B, H, C, W)라면 (B, C, H, W)로 permute 처리
#                 if augmented.shape[1] != 3 and augmented.shape[2] == 3:
#                     augmented = augmented.permute(0, 2, 1, 3)
#                 return augmented
#             elif r < 0.66:
#                 # Jigsaw 적용: 각 이미지에 대해 개별적으로 적용
#                 jigsaw_aug = []
#                 for img in sample:  # img: (3, 224, 224)
#                     jigsaw_img = self.jigsaw(img)
#                     jigsaw_aug.append(jigsaw_img)
#                 jigsaw_aug = torch.stack(jigsaw_aug)  # (11, 3, 224, 224)
#                 return jigsaw_aug
#             else:
#                 # GridMask 적용: 배치 단위 적용
#                 augmented = self.gridmask(sample)
#                 return augmented
#         return sample

# # mtfv4_4: success
# class AugmentationTransform:
#     def __init__(self, image_size=224, use_augmentation=True):
#         """
#         image_size: 최종 이미지 크기 (예: 224)
#         use_augmentation: 증강을 활성화할지 여부 (True/False)
#         """
#         self.use_augmentation = use_augmentation
#         if self.use_augmentation:
#             # CutMix 증강 모듈 인스턴스화 (Kornia의 RandomCutMixV2는 이미지와 라벨을 함께 처리)
#             self.cutmix = K.RandomCutMixV2(
#                 p=1,            # CutMix 적용 확률
#                 same_on_batch=False  # 배치 내 각 이미지에 대해 개별적으로 적용
#             )
#             self.jigsaw = RandomJigsaw(grid_size=2)
#         else:
#             self.cutmix = None
#             self.jigsaw = None

#     def __call__(self, sample):
#         """
#         sample: torch.Tensor, shape (11, 3, 224, 224) – 하나의 샘플 내 여러 이미지 (예: 11개 태스크)
#         label: 해당 라벨 (CutMix의 경우 혼합된 라벨이 반환됨)
        
#         - use_augmentation이 True이면, 50% 확률로 CutMix를 적용하고, 그렇지 않으면 Jigsaw를 적용합니다.
#         - CutMix는 라벨도 함께 처리하므로, jigsaw의 경우 label은 그대로 반환합니다.
#         """
#         if self.use_augmentation:
#             r = random.random()
#             # 랜덤하게 CutMix 또는 Jigsaw를 선택 (여기서는 50% 확률)
#             if r < 0.5:
#                 # CutMix 적용: RandomCutMixV2는 (augmented, new_label)을 반환합니다.
#                 augmented = self.cutmix(sample)
#                 # 만약 augmented의 shape가 (B, H, C, W)라면 (B, C, H, W)로 permute 처리
#                 if augmented.shape[1] != 3 and augmented.shape[2] == 3:
#                     augmented = augmented.permute(0, 2, 1, 3)
#                 return augmented
#             else:
#                 # Jigsaw 적용: 각 이미지에 대해 개별적으로 jigsaw를 적용합니다.
#                 jigsaw_aug = []
#                 for img in sample:  # img의 shape: (3, 224, 224)
#                     jigsaw_img = self.jigsaw(img)
#                     jigsaw_aug.append(jigsaw_img)
#                 jigsaw_aug = torch.stack(jigsaw_aug)  # (11, 3, 224, 224)
                
#                 return jigsaw_aug
#         return sample
    
# mtfv4_6: fail
class AugmentationTransform:
    def __init__(self, image_size=224, use_augmentation=True):
        """
        image_size: 최종 이미지 크기 (예: 224)
        use_augmentation: 증강을 활성화할지 여부 (True/False)
        """
        self.use_augmentation = use_augmentation
        if self.use_augmentation:
            # CutMix 증강 모듈 인스턴스화 (Kornia의 RandomCutMixV2는 이미지와 라벨을 함께 처리)
            self.cutmix = K.RandomCutMixV2(
                p=0.5,            # CutMix 적용 확률
                same_on_batch=False  # 배치 내 각 이미지에 대해 개별적으로 적용
            )
            # self.randomerase = K.RandomErasing(
            #     p=0.5, 
            #     scale=(0.02, 0.08), 
            #     ratio=(0.3, 3.3), 
            #     value=0, 
            #     same_on_batch=False)
            self.jigsaw = RandomJigsaw(grid_size=2)
        else:
            self.cutmix = None
            self.jigsaw = None
            self.randomerase = None

    def __call__(self, sample):
        """
        sample: torch.Tensor, shape (11, 3, 224, 224) – 하나의 샘플 내 여러 이미지 (예: 11개 태스크)
        label: 해당 라벨 (CutMix의 경우 혼합된 라벨이 반환됨)
        
        - use_augmentation이 True이면, 50% 확률로 CutMix를 적용하고, 그렇지 않으면 Jigsaw를 적용합니다.
        - CutMix는 라벨도 함께 처리하므로, jigsaw의 경우 label은 그대로 반환합니다.
        """
        if self.use_augmentation:
            r = random.random()
            if r < 0.5:
                # Jigsaw 적용: 각 이미지에 대해 개별적으로 jigsaw를 적용합니다.
                jigsaw_aug = []
                for img in sample:  # img의 shape: (3, 224, 224)
                    jigsaw_img = self.jigsaw(img)
                    jigsaw_aug.append(jigsaw_img)
                sample = torch.stack(jigsaw_aug)  # (11, 3, 224, 224)
                del(jigsaw_aug)  # 메모리 해제
            # CutMix 적용: RandomCutMixV2는 (augmented, new_label)을 반환합니다.
            augmented = self.cutmix(sample)
            # 만약 augmented의 shape가 (B, H, C, W)라면 (B, C, H, W)로 permute 처리
            if augmented.shape[1] != 3 and augmented.shape[2] == 3:
                augmented = augmented.permute(0, 2, 1, 3)
                
            # augmented = self.randomerase(augmented)
            return augmented

        return sample

# mtfv4_16

# class AugmentationTransform:
#     def __init__(self, image_size=224, use_augmentation=True):
#         """
#         image_size: 최종 이미지 크기 (예: 224)
#         use_augmentation: 증강을 활성화할지 여부 (True/False)
#         """
#         self.use_augmentation = use_augmentation
#         if self.use_augmentation:
#             # CutMix 증강 모듈 인스턴스화 (Kornia의 RandomCutMixV2는 이미지와 라벨을 함께 처리)
#             self.cutmix = K.RandomCutMixV2(
#                 p=0.5,              # CutMix 적용 확률
#                 same_on_batch=False # 배치 내 각 이미지에 대해 개별 적용
#             )
#             self.jigsaw = RandomJigsaw(grid_size=14)  # 사용자 정의 Jigsaw 증강 (입력: (C,H,W) 또는 (N,C,H,W))
#         else:
#             self.cutmix = None
#             self.jigsaw = None

#     def __call__(self, sample):
#         """
#         sample: torch.Tensor, shape (Tasks, Sensors, Modalities, H, W)
#           - Tasks: 태스크 수 (예: 11)
#           - Modalities: 모달리티 수 (예: GS, Scalogram, Spectrogram → 3)
#           - Sensors: 센서 채널 수 (예: 3)
#           - H, W: 이미지 크기 (예: 224, 224)

#         증강:
#          - use_augmentation이 True이면, 50% 확률로 Jigsaw 또는 CutMix 중 한 augmentation을 적용합니다.
#          - 두 경우 모두 전체 이미지를 벡터화하여 (N, 1, H, W)로 처리한 후 원래 shape로 복원합니다.

#         반환:
#           증강된 sample, 동일한 shape (Tasks, Sensors, Modalities, H, W)
#         """
#         if not self.use_augmentation:
#             return sample

#         # sample shape는 (T, S, M, H, W)
#         tasks, sensors, modalities, H, W = sample.shape
#         r = random.random()
        
#         # flatten: (T * S * M, H, W) → unsqueeze로 (N, 1, H, W)
#         sample = sample.reshape(-1, modalities, H, W)
        
#         jigsaw_aug = []  # Jigsaw 증강을 위한 리스트
#         if r < 0.5:
#             for img in sample:  # img의 shape: (3, 224, 224)
#                 jigsaw_img = self.jigsaw(img)
#                 jigsaw_aug.append(jigsaw_img)
#             sample = torch.stack(jigsaw_aug)  # (33, 3, 224, 224)
#         augmented = self.cutmix(sample)
#         # 만약 augmented의 shape가 (B, H, C, W)라면 (B, C, H, W)로 permute 처리
#         if augmented.shape[1] != 3 and augmented.shape[2] == 3:
#             augmented = augmented.permute(0, 2, 1, 3)
        
#         # 복원: 채널 차원을 제거하고, 원래 (T, M, S, H, W) shape로 reshape
#         sample = augmented.view(tasks, sensors, modalities, H, W)
#         return sample




class MyDataset(Dataset):
    def __init__(self, X, y, subjects=None, transform=None):
        """
        X: 특징 벡터를 담은 numpy array
        y: 레이블을 담은 numpy array
        subjects: subject 정보를 담은 array (없으면 None)
        transform: 샘플에 전처리 적용 (없으면 None)
        """
        self.X = X
        self.y = y
        self.subjects = subjects
        self.transform = transform
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.y[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.subjects is not None:
            subject = self.subjects[idx]
            return sample, label, subject
        return sample, label


def get_kfold_dataloaders(dataset, n_splits=5, batch_size=32, shuffle=True, num_workers=0):
    """
    Stratified KFold를 이용하여 n_splits-fold 교차검증용 DataLoader들을 생성합니다.
    
    Args:
      dataset: 라벨 정보를 포함하는 데이터셋 (예: dataset.targets 혹은 (data, label) 튜플을 반환)
      n_splits: fold 개수
      batch_size: 학습 시 배치 크기
      shuffle: 데이터를 섞을지 여부
      num_workers: DataLoader의 워커 수
      
    Returns:
      각 fold별로 (train_loader, val_loader) 튜플의 리스트.
    """
    # 데이터셋에서 라벨 추출 (dataset.targets가 없으면 각 샘플에서 직접 추출)
    try:
        labels = np.array(dataset.y)
    except AttributeError:
        labels = np.array([label for _, label in dataset])
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=42)
    folds = []
    indices = np.arange(len(dataset))
    
    for train_idx, val_idx in skf.split(indices, labels):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, num_workers=num_workers)
        folds.append((train_loader, val_loader))
        
    return folds


# Optional: 간단한 테스트 코드
if __name__ == '__main__':
    # experiment 설정 예시: 'e' 설정은 mtf_feature_extraction.py의 PreprocessingPipeline을 사용하여 MTF 전처리를 수행
    experiment_config = {
        "mode": "pd_vs_hc",
        "channel_filter": "Both",
        "experiment": "e",      # 'e'는 MTF 전처리 (PreprocessingPipeline.transform)
        "data": "movement"      # 데이터셋 타입 (예: "movement")
    }
    
    # utils.py에 정의된 get_experiment_data를 이용하여 데이터 로드
    x, y, c, channels = get_experiment_data(experiment_config)
    print("Features shape:", np.array(x).shape)
    print("Labels shape:", np.array(y).shape)
    
    
# import torch
# import matplotlib.pyplot as plt
# import random

# # 위에서 정의한 RandomJigsaw, RandomGridMask, AugmentationTransform 클래스가 이미 임포트되어 있다고 가정합니다.

# def test_augmentation():
#     # 더미 데이터 생성: (11, 3, 224, 224), 값은 [0,1) 범위의 랜덤값
#     sample = torch.rand(11, 3, 224, 224)
    
#     # 증강 transform 생성 (use_augmentation=True이면 세 가지 증강 중 하나가 무작위로 적용됨)
#     aug_transform = AugmentationTransform(image_size=224, use_augmentation=True)
    
#     # 증강 적용
#     augmented_sample = aug_transform(sample)
    
#     print("Original sample shape:", sample.shape)
#     print("Augmented sample shape:", augmented_sample.shape)
    
#     # 모든 태스크의 이미지를 시각화
#     n_tasks = sample.shape[0]
#     plt.figure(figsize=(20, 10))
    
#     for i in range(n_tasks):
#         original_img = sample[i].permute(1, 2, 0).numpy()  # (224, 224, 3)
#         augmented_img = augmented_sample[i].permute(1, 2, 0).detach().numpy()  # (224, 224, 3)
        
#         plt.subplot(n_tasks, 2, 2*i + 1)
#         plt.imshow(original_img)
#         plt.title(f"Original Image {i+1}")
#         plt.axis("off")
        
#         plt.subplot(n_tasks, 2, 2*i + 2)
#         plt.imshow(augmented_img)
#         plt.title(f"Augmented Image {i+1}")
#         plt.axis("off")
    
#     plt.tight_layout()
#     plt.show()

# if __name__ == '__main__':
#     test_augmentation()


