# model.py
import torch
import torch.nn as nn
import timm
from models.GRL import grad_reverse

class TimeSeriesClassifier(nn.Module):
    def __init__(self, mtf_image_size=224, convnext_out_dim=1280, num_classes=1,
                 num_subjects=None, device='cpu'):
        """
        mtf_image_size: MTF 변환 후 이미지 크기 (224)
        convnext_out_dim: ConvNeXt feature 차원 (예: 1280)
        num_classes: 최종 분류 클래스 수 (이진 분류이면 1, BCEWithLogitsLoss 사용)
        device: 모델이 올라갈 device
        """
        super().__init__()
        self.num_classes = num_classes
        self.mtf_image_size = mtf_image_size
        self.device = device
        self.num_subjects = num_subjects
        
        # timm 라이브러리를 사용해 feature extractor 생성 (예시: mobilenetv3_large)
        self.convnext = timm.create_model('timm/mobilenetv3_large_100.ra4_e3600_r224_in1k', pretrained=True)
        self.convnext.reset_classifier(0)  # 마지막 fc 헤드 제거
        
        # 최종 분류를 위한 MLP head 구성
        self.fc_feature = nn.Sequential(
            nn.LayerNorm(convnext_out_dim),
            nn.Linear(convnext_out_dim, convnext_out_dim // 2),
            nn.ReLU(),
            nn.Linear(convnext_out_dim // 2, 100)
        )
        
        self.fc_cls = nn.Sequential(
            nn.LayerNorm(1100),
            nn.Linear(1100, 4400),
            nn.ReLU(),
            nn.Linear(4400, num_classes)
        )
        
        # subject 분류기를 위한 branch (subject 정보가 있을 경우)
        if self.num_subjects is not None:
                    # 최종 분류를 위한 MLP head 구성
            self.fc_feature_subject = nn.Sequential(
                nn.LayerNorm(convnext_out_dim),
                nn.Linear(convnext_out_dim, convnext_out_dim // 2),
                nn.ReLU(),
                nn.Linear(convnext_out_dim // 2, 100)
            )
            
            self.fc_cls_subject = nn.Sequential(
                nn.LayerNorm(1100),
                nn.Linear(1100, 4400),
                nn.ReLU(),
                nn.Linear(4400, num_subjects)
            )
        
    def forward(self, x, grl_lambda=1.0):
        """
        x: 입력 텐서, shape = (B, 11, 3, 224, 224)
        반환:
          - 이진 분류의 경우: (B,) 텐서 (BCEWithLogitsLoss 사용)
          - 다중 분류의 경우: (B, num_classes) 텐서
        """
        B, T, C, H, W = x.size()  # T는 task 수 (여기서는 11)
        # Batch와 task 차원을 병합: (B*T, 3, 224, 224)
        x = x.view(B * T, C, H, W)
        # BatchNorm2d 적용
        # x = self.batch_norm(x)
        # ConvNeXt를 통해 feature 추출: (B*T, convnext_out_dim)
        features = self.convnext(x)
        # 다시 (B, T, convnext_out_dim) 형태로 복원
        features = features.view(B, T, -1)
        
        # subject branch: 각 샘플에 대해 flatten한 feature를 만듦
        if self.num_subjects is not None:
            # global_features = torch.mean(features, dim=1)  # (B, convnext_out_dim)
            reversed_features = grad_reverse(features, grl_lambda)
            logits_sub = self.fc_feature_subject(reversed_features)  # (B, T, 100)
            flatten_sub = logits_sub.view(B, -1)         # (B, 11*100 = 1100)
            subject_logits = self.fc_cls_subject(flatten_sub)
        else:
            subject_logits = None

        # Task 차원을 채널 축으로 옮김: (B, convnext_out_dim, T)
        # features = features.permute(0, 2, 1)
        # Task별 FC 적용하여 각 task의 feature를 하나의 값으로 결합: (B, convnext_out_dim, 1)
        # task_logits = self.fc_task(features).squeeze(-1)  # (B, convnext_out_dim)
        # 최종 분류 head 적용: (B, num_classes)
        logits = self.fc_feature(features)  # (B, T, 100)
        flatten = logits.view(B, -1)         # (B, 11*100 = 1100)
        main_logits = self.fc_cls(flatten)
        if self.num_classes == 1:
            main_logits = main_logits.squeeze(-1)
        return main_logits, subject_logits

# Optional: 모델 동작 테스트 (forward pass)
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 예시로 subject 클래스 수를 10으로 가정
    model = TimeSeriesClassifier(mtf_image_size=224, convnext_out_dim=1280, num_classes=1, num_subjects=10, device=device)
    model.to(device)
    dummy_input = torch.randn(2, 11, 3, 224, 224).to(device)
    main_out, subj_out = model(dummy_input)
    print("Main output shape:", main_out.shape)
    if subj_out is not None:
        print("Subject output shape:", subj_out.shape)

