from scipy.signal import welch
import numpy as np


def bandpower(x, srate=100, steps=100, cut=(1, 20), scale=True):
    """
    The power spectral density is computed in discrete 1 Hertz steps using Welch’s method.
    We only consider the values from 1 Hz to 19 Hz.
    """
    fs, pxx = welch(x, fs=srate, nperseg=steps, scaling="density")
    band_powers = pxx
    if cut is not None:
        band_powers = band_powers[cut[0]:cut[1]]
    if scale:
        band_powers = np.log10(band_powers)
    return band_powers


def std_windowed(x):
    """
    The time series is split into four segments of equal length.
    For each segment, the standard deviation is computed.
    """
    len_segm = int(len(x) / 4)
    stats = []
    for n in range(4):
        segm_data = x[n*len_segm:n*len_segm+len_segm]
        stats.extend([np.std(segm_data)])
    return stats


def abs_energy_windowed(x):
    """
    The time series is split into four segments of equal length.
    For each segment, the sum of absolute energy is computed.
    """
    len_segm = int(len(x) / 4)
    stats = []
    for n in range (4):
        segm_data = x[n*len_segm:n*len_segm+len_segm]
        stats.extend([np.sum(np.abs(segm_data))])
    return stats


def abs_max_windowed(x):
    """
    The time series is split into four segments of equal length.
    For each segment, the maximum absolute amplitude is computed.
    """
    len_segm = int(len(x) / 4)
    stats = []
    for n in range(4):
        segm_data = x[n*len_segm:n*len_segm+len_segm]
        stats.extend([np.max(np.abs(segm_data))])
    return stats

# Additional functions for feature extraction

# def spectral_entropy(x, srate=100, steps=100, cut=(1,20), scale=True):
#     """
#     Welch 방법을 이용하여 신호의 파워 스펙트럼으로부터 스펙트럴 엔트로피를 계산.
#     엔트로피는 주파수 성분의 분포가 얼마나 고르게 퍼져있는지를 나타냄.
#     """
#     fs, pxx = welch(x, fs=srate, nperseg=steps, scaling="density")
#     # 지정된 범위의 스펙트럼 추출
#     band_pxx = pxx[cut[0]:cut[1]] if cut is not None else pxx
#     # 확률 분포로 정규화
#     p_norm = band_pxx / np.sum(band_pxx + 1e-10)
#     entropy = -np.sum(p_norm * np.log(p_norm + 1e-10))
#     if scale:
#         entropy = np.log10(entropy + 1e-10)
#     # 결과를 일관성을 위해 배열로 반환
#     return np.array([entropy])

def zero_crossing_rate_windowed(x):
    """
    시계열을 4등분하여 각 구간의 zero-crossing 비율을 계산.
    zero-crossing rate는 신호가 0을 기준으로 몇 번 교차하는지를 나타냄.
    """
    len_segm = int(len(x) / 4)
    stats = []
    for n in range(4):
        segm_data = x[n*len_segm:n*len_segm+len_segm]
        # np.diff(np.sign())를 이용해 부호가 바뀐 지점을 탐지
        zero_crossings = np.where(np.diff(np.sign(segm_data)))[0]
        stats.append(len(zero_crossings) / len(segm_data))
    return stats

# def rms_windowed(x):
#     """
#     시계열을 4등분하여 각 구간의 Root Mean Square (RMS) 값을 계산.
#     RMS는 신호의 에너지 척도로 자주 사용됨.
#     """
#     len_segm = int(len(x) / 4)
#     stats = []
#     for n in range(4):
#         segm_data = x[n*len_segm:n*len_segm+len_segm]
#         stats.append(np.sqrt(np.mean(segm_data**2)))
#     return stats

# def mean_windowed(x):
#     """
#     시계열을 4등분하여 각 구간의 평균 값을 계산.
#     """
#     len_segm = int(len(x) / 4)
#     stats = []
#     for n in range(4):
#         segm_data = x[n*len_segm:n*len_segm+len_segm]
#         stats.append(np.mean(segm_data))
#     return stats

# 기존 파이프라인에 추가적인 함수들을 포함
processing_pipeline = [
    bandpower,
    std_windowed,
    abs_energy_windowed,
    abs_max_windowed,
    # spectral_entropy,
    zero_crossing_rate_windowed,
    # rms_windowed,
    # mean_windowed
]


def feature_extraction(x):
    """
    The complete feature extraction pipeline applied to the data matrix x, where each row encodes one sample.
    """
    features = []
    for func in processing_pipeline:
        features.append(np.apply_along_axis(func, 1, x))
    # Concatenate output to one feature vector per sample
    # features = np.concatenate(features, axis=1)
    features = features[0]
    # features = features.flatten()
    return features

# 예시: 임의의 데이터에 대해 특징 추출
if __name__ == "__main__":
    # 예시 신호: 100 샘플, 각각 길이 2046
    x = np.random.randn(1, 132, 976)
    feat = feature_extraction(x)
    # feat = feat.reshape(1, 2904, -1)
    print("Extracted feature vector shape:", feat.shape)
