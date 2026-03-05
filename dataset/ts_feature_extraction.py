import torch
import torch.nn.functional as F
import numpy as np
from pyts.image import MarkovTransitionField, GramianAngularField
import pywt
import concurrent.futures
from scipy.signal import spectrogram

def reshape_data(x):
    """
    x: torch.Tensor of shape (B, 132, 976)
    반환: torch.Tensor of shape (B, 11, 2, 2, 3, 976)
    (11 = 132/12, 2*2*3=12)
    """
    B = x.shape[0]
    x = x.view(B, -1, 12, 976)  # (B, 11, 12, 976)
    x = x.view(B, -1, 2, 2, 3, 976)  # (B, 11, 2, 2, 3, 976)
    return x

def vectorized_pca_reduce(x):
    """
    x: torch.Tensor of shape (B, 11, 2, 2, 3, 976)
    각 grid cell의 (3,976) 데이터를 PCA를 통해 첫 번째 주성분으로 투영하여
    (B, 11, 2, 2, 976) 형태의 시계열로 반환.
    """
    B, tasks, h, w, channels, time = x.shape
    X = x.permute(0, 1, 2, 3, 5, 4).contiguous()  # (B, tasks, h, w, time, channels)
    mean = X.mean(dim=4, keepdim=True)
    X_centered = X - mean
    cov = torch.matmul(X_centered.transpose(-2, -1), X_centered) / (time - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    principal_component = eigvecs[..., -1]  # (B, tasks, h, w, channels)
    projection = (X_centered * principal_component.unsqueeze(-2)).sum(dim=-1)
    return projection  # (B, tasks, h, w, time)


# def compute_spectrogram(signal, fs=100, nperseg=128, noverlap=64, nfft=128, output_size=112):
#     """
#     단일 1D 시계열 -> Spectrogram (112x112) 반환
#     """
#     f, t, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    
#     # Trim 고주파 영역 (예: 0~25Hz)
#     freq_mask = f <= 25
#     Sxx = Sxx[freq_mask, :]

#     # log + percentile normalization
#     Sxx_log = np.log1p(Sxx)
#     vmin = np.percentile(Sxx_log, 5)
#     vmax = np.percentile(Sxx_log, 95)
#     Sxx_norm = np.clip((Sxx_log - vmin) / (vmax - vmin + 1e-8), 0, 1)

#     # Resize to (112, 112)
#     Sxx_tensor = torch.tensor(Sxx_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
#     Sxx_resized = F.interpolate(Sxx_tensor, size=(output_size, output_size), mode='bilinear', align_corners=False)

#     return Sxx_resized.squeeze()

def compute_spectrogram(signal, fs=100, nperseg=128, noverlap=64, nfft=128, output_size=112):
    """
    단일 1D 시계열 -> Spectrogram (112x112) 반환
    """
    f, t, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    
    # Trim 고주파 영역 (예: 0~25Hz)
    freq_mask = f <= 40
    Sxx = Sxx[freq_mask, :]

    # log + percentile normalization
    Sxx_log = np.log1p(Sxx)
    vmin = np.percentile(Sxx_log, 1)
    vmax = np.percentile(Sxx_log, 99)
    Sxx_norm = np.clip((Sxx_log - vmin) / (vmax - vmin + 1e-8), 0, 1)

    # Resize to (112, 112)
    Sxx_tensor = torch.tensor(Sxx_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    Sxx_resized = F.interpolate(Sxx_tensor, size=(output_size, output_size), mode='bilinear', align_corners=False)

    return Sxx_resized.squeeze()


def apply_spectrogram(x, output_size=112):
    """
    x: torch.Tensor (B, 11, 4, 976)
    출력: (B, 11, 224, 224)
    """
    B, tasks, channels, time = x.shape
    x_np = x.cpu().numpy()
    spectro_images = torch.zeros(B, tasks, channels, output_size, output_size)

    for b in range(B):
        for t in range(tasks):
            for c in range(channels):
                sig = x_np[b, t, c]
                img = compute_spectrogram(sig, output_size=output_size)
                spectro_images[b, t, c] = img

    # 2×2 concat → (B, 11, 224, 224)
    top = torch.cat([spectro_images[:, :, 0], spectro_images[:, :, 1]], dim=-1)
    bottom = torch.cat([spectro_images[:, :, 2], spectro_images[:, :, 3]], dim=-1)
    out = torch.cat([top, bottom], dim=-2)

    return out

class PreprocessingPipeline:
    """
    입력: (132,976) 또는 (B,132,976)
    처리 순서:
      1. reshape: (B,132,976) → (B,11,2,2,3,976)
      2. PCA: (B,11,2,2,3,976) → (B,11,2,2,976)
      3. 각 grid cell별 시계열에 대해 MTF, GS, Scalogram 계산
      4. 각 feature별로 2×2 mosaic 구성 → (B, tasks, image_size*2, image_size*2)
      5. 세 mosaic를 채널 차원에서 stack하여 (B, tasks, 3, image_size*2, image_size*2) 출력
    """
    def __init__(self, image_size=112, device='cpu', scalogram_workers=4):
        self.image_size = image_size
        self.device = device
        # self.mtf = MarkovTransitionField(image_size=image_size, n_bins=8, overlapping=True)
        self.gs = GramianAngularField(image_size=image_size, method='summation', sample_range=(0, 1), overlapping=True)
        self.scalogram_workers = scalogram_workers  # 병렬 처리할 워커 수
    
    def scalogram_transform(self, ts):
        """
        ts: 1D numpy array, 길이 L
        반환: scalogram 이미지 (image_size x image_size)
        """
        scales = np.arange(1, 40)  # 조정 가능한 scales 범위
        coef, _ = pywt.cwt(ts, scales, 'morl')
        scalogram = np.abs(coef) ** 2  # (30, L)
        # 2D 보간(bilinear)로 image_size×image_size 크기로 resize
        vmin = np.percentile(scalogram, 1)
        vmax = np.percentile(scalogram, 99)
        scalogram_norm = np.clip((scalogram - vmin) / (vmax - vmin + 1e-8), 0, 1)
        scalogram_tensor = torch.tensor(scalogram_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,30,L)
        scalogram_resized = F.interpolate(scalogram_tensor, size=(self.image_size, self.image_size),
                                          mode='bilinear', align_corners=False)
        scalogram_resized = scalogram_resized.squeeze().numpy()  # (image_size, image_size)
        return scalogram_resized

    def transform(self, x):
        """
        x: numpy.ndarray 또는 torch.Tensor, shape (132,976) 또는 (B,132,976)
        반환:
           단일 샘플 → (11, 3, image_size*2, image_size*2)
           배치 샘플 → (B, 11, 3, image_size*2, image_size*2)
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        x = x.float().to(self.device)
        
        single_sample = False
        if x.ndim == 2:
            single_sample = True
            x = x.unsqueeze(0)  # (1, 132, 976)
        
        B = x.size(0)
        # 1. reshape 및 PCA
        x = reshape_data(x)
        x = vectorized_pca_reduce(x)
        # 여기서는 grid 평균 없이 grid cell별 시계열 유지
        B, tasks, grid_h, grid_w, t = x.shape  # grid_h=2, grid_w=2
        
        x_ = x.view(B, -1, 4, t)  # (B, tasks, 4, t)
        spectrogram_results = apply_spectrogram(x_)
        
        # 2. grid cell별 시계열 flatten
        x_flat = x.view(-1, t).cpu().numpy()  # (B * tasks * 4, t)
        
        # 3. MTF, GS는 배치 변환
        # mtf_results = self.mtf.fit_transform(x_flat)  # (B*tasks*4, image_size, image_size)
        gs_results = self.gs.fit_transform(x_flat)      # (B*tasks*4, image_size, image_size)
        
        # 4. Scalogram 계산: 병렬 처리를 통한 효율 개선
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.scalogram_workers) as executor:
            scalogram_list = list(executor.map(self.scalogram_transform, x_flat))
        scalogram_results = np.stack(scalogram_list, axis=0)  # (B*tasks*4, image_size, image_size)
        
        # 5. numpy → torch tensor 변환 후 grid cell별 재배열
        new_shape = (B, tasks, grid_h, grid_w, self.image_size, self.image_size)
        # mtf_tensor = torch.tensor(mtf_results, device=self.device, dtype=torch.float32).view(*new_shape)
        
        spectrogram_tensor = spectrogram_results.clone().detach().to(self.device).view(*new_shape)
        gs_tensor = torch.tensor(gs_results, device=self.device, dtype=torch.float32).view(*new_shape)
        scalogram_tensor = torch.tensor(scalogram_results, device=self.device, dtype=torch.float32).view(*new_shape)
        
        # 6. 2×2 mosaic 구성 함수
        def mosaic(tensor):
            tensor = tensor.permute(0, 1, 2, 4, 3, 5).contiguous()  # (B, tasks, grid_h, image_size, grid_w, image_size)
            return tensor.view(B, tasks, grid_h * self.image_size, grid_w * self.image_size)
        
        # mtf_mosaic = mosaic(mtf_tensor)
        spectrogram_mosaic = mosaic(spectrogram_tensor)
        gs_mosaic = mosaic(gs_tensor)
        scalogram_mosaic = mosaic(scalogram_tensor)
        
        # 7. 세 mosaic를 채널 차원에서 stack: (B, tasks, 3, image_size*2, image_size*2)
        combined = torch.stack([gs_mosaic, scalogram_mosaic, spectrogram_mosaic], dim=2)
        if single_sample:
            combined = combined.squeeze(0)
        return combined

# 사용 예시
if __name__ == '__main__':
    # 단일 샘플 입력: (132,976)
    x_single = np.random.randn(132, 976)
    preprocessor = PreprocessingPipeline(image_size=112, device='cpu', scalogram_workers=4)
    x_preprocessed_single = preprocessor.transform(x_single)
    print("Single sample preprocessed shape:", x_preprocessed_single.shape)
    # 예상 출력: (11, 3, 224, 224) -> 112*2 = 224
    
    # 배치 입력 예시: (8,132,976)
    x_batch = np.random.randn(8, 132, 976)
    x_preprocessed_batch = preprocessor.transform(x_batch)
    print("Batch preprocessed shape:", x_preprocessed_batch.shape)
    # 예상 출력: (8, 11, 3, 224, 224)
