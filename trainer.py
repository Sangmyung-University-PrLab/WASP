# integrated_trainer.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import itertools
from torch.utils.data import DataLoader, WeightedRandomSampler
import pandas as pd
from dataset.utils import get_file_list

from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, f1_score, precision_score, confusion_matrix
from dataset.dataloader_e import get_experiment_data, get_kfold_dataloaders, MyDataset, AugmentationTransform
from models.nn_custom import TimeSeriesClassifier
from utils.sample_weighting import get_balanced_weights
from utils.cosineannealingwarmup import CosineAnnealingWarmupRestarts
import kornia.augmentation as K

def plot_confusion_matrix(cm, class_names=['Negative', 'Positive'], root='./', exp_name='./', epoch=None, fold_idx=None):
    """
    Confusion Matrix를 matplotlib figure로 시각화하는 함수.
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=400)
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    tick_marks = np.arange(len(class_names))
    ax.set(
        xticks=tick_marks,
        yticks=tick_marks,
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    save_folder = f'{root}/confusion_matrix/{exp_name}'
    os.makedirs(save_folder, exist_ok=True)
    # Save the figure to a file
    if fold_idx is not None and epoch is not None:
        plt.savefig(os.path.join(save_folder, f'confusion_matrix_fold{fold_idx}_epoch{epoch}.png'))
    else:
        plt.savefig(os.path.join(save_folder, 'confusion_matrix.png'))
        
    plt.close(fig)

# def train_epoch(model, dataloader, criterion, optimizer, device):
#     model.train()
#     running_loss = 0.0
#     total = 0
#     all_preds = []
#     all_labels = []
#     for inputs, labels in dataloader:
#         inputs = inputs.to(device)
#         labels = labels.to(device).float()  # 이진 분류 가정

#         optimizer.zero_grad()
#         outputs = model(inputs)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
        
#         running_loss += loss.item() * inputs.size(0)
#         preds = (torch.sigmoid(outputs) > 0.5).long()
#         all_preds.append(preds.cpu().numpy())
#         all_labels.append(labels.cpu().numpy())
#         total += inputs.size(0)
#     epoch_loss = running_loss / total
#     y_true = np.concatenate(all_labels)
#     y_pred = np.concatenate(all_preds)
#     train_acc = accuracy_score(y_true, y_pred)
#     return epoch_loss, train_acc

def train_epoch(model, dataloader, main_criterion, subject_criterion, optimizer, grl_lambda, device, lambda_subject=0.2):
    model.train()
    running_loss = 0.0
    total = 0
    all_main_preds = []
    all_labels = []
    for data in dataloader:
        # 데이터셋이 (sample, label, subject)를 반환하도록 가정
        inputs, labels, subjects = data
        inputs = inputs.to(device)
        labels = labels.to(device).float()  # 이진 분류의 경우
        subjects = subjects.to(device).long()  # subject는 클래스 인덱스
        
        optimizer.zero_grad()
        main_logits, subject_logits = model(inputs, grl_lambda=grl_lambda)
        
        main_loss = main_criterion(main_logits, labels)
        subject_loss = subject_criterion(subject_logits, subjects)
        loss = main_loss + lambda_subject * subject_loss
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        preds = (torch.sigmoid(main_logits) > 0.5).long()
        all_main_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        total += inputs.size(0)
        
        # accuracy 계산 (이진 분류)
        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_main_preds)
        train_acc = accuracy_score(y_true, y_pred)
        
        # subject accuracy 계산 (optional)
        subject_preds = torch.argmax(subject_logits, dim=1)
        subject_acc = accuracy_score(subjects.cpu().numpy(), subject_preds.cpu().numpy())
        
    epoch_loss = running_loss / total
    # 추가 평가지표 계산...
    return epoch_loss, main_loss.item(), subject_loss.item(), train_acc, subject_acc  # 또는 평가지표와 함께 반환



def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels, _ in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device).float()
            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).long()
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            total += inputs.size(0)
    epoch_loss = running_loss / total
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    
    # 계산할 지표
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    
    # Confusion Matrix 계산
    cm = confusion_matrix(y_true, y_pred)
    
    metrics_dict = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "recall": rec,
        "f1": f1,
        "precision": prec,
        "confusion_matrix": cm  # confusion matrix 추가
    }
    return epoch_loss, metrics_dict


def train_epoch_multiclass(model, dataloader, main_criterion, subject_criterion, optimizer, grl_lambda, device, lambda_subject=0.2):
    model.train()
    running_loss = 0.0
    total = 0
    all_main_preds = []
    all_labels = []
    all_sub_preds = []
    all_subjects = []

    for inputs, labels, subjects in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device).long()
        subjects = subjects.to(device).long()

        optimizer.zero_grad()
        main_logits, subject_logits = model(inputs, grl_lambda=grl_lambda)

        main_loss = main_criterion(main_logits, labels)
        subject_loss = subject_criterion(subject_logits, subjects)
        loss = main_loss + lambda_subject * subject_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        preds = torch.argmax(main_logits, dim=1)
        all_main_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

        sub_preds = torch.argmax(subject_logits, dim=1)
        all_sub_preds.append(sub_preds.cpu().numpy())
        all_subjects.append(subjects.cpu().numpy())

        total += inputs.size(0)

    epoch_loss = running_loss / total
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_main_preds)
    train_acc = accuracy_score(y_true, y_pred)

    y_sub_true = np.concatenate(all_subjects)
    y_sub_pred = np.concatenate(all_sub_preds)
    subject_acc = accuracy_score(y_sub_true, y_sub_pred)

    return epoch_loss, main_loss.item(), subject_loss.item(), train_acc, subject_acc

def validate_epoch_multiclass(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels, _ in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device).long()
            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            total += inputs.size(0)

    epoch_loss = running_loss / total
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    
    # 계산할 지표
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    prec = precision_score(y_true, y_pred, average='macro')
    
    # Confusion Matrix 계산
    cm = confusion_matrix(y_true, y_pred)
    
    metrics_dict = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "recall": rec,
        "f1": f1,
        "precision": prec,
        "confusion_matrix": cm  # confusion matrix 추가
    }
    return epoch_loss, metrics_dict

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs, writer, fold_idx, mode, root, exp_name):
    best_val_bal_acc = 0.0
    best_val_acc = 0.0
    best_state = None
    best_metrics = {}
    best_epoch = -1
    grl_lambda = 0
    
    for epoch in range(num_epochs):
        # grl_lambda를 0~1.5까지 epoch에 따른 선형 스케줄링
        grl_lambda = min(1.0, grl_lambda + (1.0 / num_epochs))
        
        if mode == "all":
            train_loss, cls_loss, dom_loss, train_acc, subject_acc = train_epoch_multiclass(
                model, train_loader, criterion[0], criterion[1], optimizer, grl_lambda, device)
            val_loss, val_metrics = validate_epoch_multiclass(model, val_loader, criterion[0], device)
        else:
            train_loss, cls_loss, dom_loss, train_acc, subject_acc = train_epoch(
                model, train_loader, criterion[0], criterion[1], optimizer, grl_lambda, device)
            val_loss, val_metrics = validate_epoch(model, val_loader, criterion[0], device)
        scheduler.step()
        val_acc = val_metrics["accuracy"]
        val_bal_acc = val_metrics["balanced_accuracy"]
        
        print(f"Fold {fold_idx+1}, Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Class Loss: {cls_loss:.4f}, Domain Loss: {dom_loss:.4f} | "
              f"Train Acc: {train_acc:.4f}, Domain Acc: {subject_acc:.4f}, GRL lambda: {grl_lambda:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val Bal Acc: {val_bal_acc:.4f}")
              
        # TensorBoard 기록 (fold 별)
        writer.add_scalar("Train/Loss", train_loss, epoch)
        writer.add_scalar("Train/Cls_Loss", cls_loss, epoch)
        writer.add_scalar("Train/Dom_Loss", dom_loss, epoch)
        writer.add_scalar("Train/Accuracy", train_acc, epoch)
        writer.add_scalar("Train/Subject_Accuracy", subject_acc, epoch)
        writer.add_scalar("Validation/Loss", val_loss, epoch)
        writer.add_scalar("Validation/Accuracy", val_acc, epoch)
        writer.add_scalar("Validation/Balanced_Accuracy", val_bal_acc, epoch)
        writer.add_scalar("Validation/Recall", val_metrics["recall"], epoch)
        writer.add_scalar("Validation/F1", val_metrics["f1"], epoch)
        writer.add_scalar("Validation/Precision", val_metrics["precision"], epoch)
        

        
        # best metric 기준 업데이트 (여기서는 balanced accuracy 기준)
        if ((1.20 * val_bal_acc) + val_acc) > ((1.20 *best_val_bal_acc) + best_val_acc):
            # Confusion Matrix 시각화 후 TensorBoard에 기록
            plot_confusion_matrix(val_metrics["confusion_matrix"], root=root, exp_name=exp_name, epoch=epoch+1, fold_idx=fold_idx+1)
            if mode == 'all':
                plot_confusion_matrix(val_metrics["confusion_matrix"],
                                      class_names=['HC', 'PD', 'DD'],
                                      root=root,
                                      exp_name=exp_name,
                                      epoch=epoch+1,
                                      fold_idx=fold_idx+1)
            else:
                plot_confusion_matrix(val_metrics["confusion_matrix"],
                                      root=root,
                                      exp_name=exp_name,
                                      epoch=epoch+1,
                                      fold_idx=fold_idx+1)
            
            best_val_bal_acc = val_bal_acc
            best_val_acc = val_acc
            best_state = model.state_dict()
            best_epoch = epoch + 1
            best_metrics = {
                "epoch": best_epoch,
                "train_loss": train_loss,
                "train_cls_loss": cls_loss,
                "train_dom_loss": dom_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_balanced_accuracy": val_bal_acc,
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"]
            }
    return best_state, best_metrics

def integrated_training(experiment_config, args=None):
    """
    experiment_config와 args를 인자로 받아 전체 데이터 로드, K-Fold 분할,
    weighted sampling 적용 및 모델 학습/검증을 수행합니다.
    
    experiment_config는 다음 key들을 포함해야 합니다:
      - mode: 예 "pd_vs_hc"
      - channel_filter: 예 "Both"
      - experiment: 'a' 또는 'e'
      - data: 예 "movement"
      - exp_name: 실험 이름 (출력 폴더 생성 등에 사용)
      - root: 결과 저장 root 디렉토리
    args는 다음 필드를 포함해야 합니다:
      - batch_size, lr, num_epochs, image_size
    """
    # 데이터 로드
    x, y, c, channels, subject_id = get_experiment_data(experiment_config, args=args)
    cv_splits = int(getattr(args, "cv_splits", 5))
    start_fold = int(getattr(args, "start_fold", 1))
    end_fold = int(getattr(args, "end_fold", cv_splits))
    use_augmentation = bool(getattr(args, "use_augmentation", False))
    num_workers = int(getattr(args, "num_workers", 0))
    mode = experiment_config.get("mode", getattr(args, "mode", "pd_vs_hc"))

    start_fold = max(1, start_fold)
    end_fold = min(cv_splits, end_fold)
    if start_fold > end_fold:
        raise ValueError(f"Invalid fold range: start_fold={start_fold}, end_fold={end_fold}")
    
    # GRL을 적용할 경우, subject_id를 0부터 시작하는 인덱스로 변환
    unique_subjects = np.unique(subject_id)
    subject_to_idx = {subj: idx for idx, subj in enumerate(unique_subjects)}
    # 각 subject를 0부터 시작하는 인덱스로 매핑
    subject_id = np.array([subject_to_idx[s] for s in subject_id])
    num_subjects = len(np.unique(subject_id))
    
    # 학습에는 증강 적용 (예시: image_size 224, 증강 활성화)
    augment_transform = AugmentationTransform(image_size=args.image_size, use_augmentation=use_augmentation)
    # MyDataset에 transform을 지정할 때, 기본 transform은 학습용으로 설정합니다.
    dataset = MyDataset(x, y, subjects=subject_id, transform=augment_transform)
    folds = get_kfold_dataloaders(
        dataset,
        n_splits=cv_splits,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_results = []
    best_metrics_all = []
    executed_folds = []
    root = experiment_config.get("root", "./")
    exp_name = experiment_config.get("exp_name", "exp_default")
    
    for fold_idx, (train_loader, val_loader) in enumerate(folds, start=1):
        if fold_idx < start_fold or fold_idx > end_fold:
            continue
        print(f"\n=== Fold {fold_idx} ===")
        writer = SummaryWriter(log_dir=f"{root}/tensorboard/{exp_name}_fold{fold_idx}")
        
        # # validation 데이터는 증강 없이 사용하도록 transform 재설정
        # # (예시로 AugmentationTransform에서 use_augmentation을 False로 지정)
        # if hasattr(val_loader.dataset, "transform"):
        #     print("Resetting validation dataset transform to no augmentation.")
        val_dataset = val_loader.dataset
        val_dataset.transform = AugmentationTransform(image_size=args.image_size, use_augmentation=False)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=val_loader.num_workers)
        print(val_loader.dataset.transform.use_augmentation)
        
        
        # Weighted Sampling 적용: training subset에 대한 balanced weight 계산
        if hasattr(train_loader.dataset, "indices"):
            subset_indices = train_loader.dataset.indices
            subset_labels = np.array([dataset.y[i] for i in subset_indices])
            subset_c = c[subset_indices]
        else:
            subset_labels = np.array(dataset.y)
            subset_c = c
        weights = get_balanced_weights(subset_labels, subset_c)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        weighted_train_loader = DataLoader(
            train_loader.dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )
        
        # 모델 생성 (nn_custom 기반 TimeSeriesClassifier)
        ## criterion: [cls_loss, dom_loss]
        if mode == "all":
            model = TimeSeriesClassifier(convnext_out_dim=1280, num_classes=3, num_subjects=num_subjects, device=device)
            model.to(device)
            criterion = [torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss()]
        else:
            model = TimeSeriesClassifier(convnext_out_dim=2048, 
                             num_classes=1, num_subjects=num_subjects, device=device)
            model.to(device)
            criterion = [torch.nn.BCEWithLogitsLoss(), torch.nn.CrossEntropyLoss()]
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = CosineAnnealingWarmupRestarts(optimizer,
                                          first_cycle_steps=args.num_epochs,
                                          cycle_mult=1.0,
                                          max_lr=args.lr,
                                          min_lr=max(args.lr / 100.0, 1e-8),
                                          warmup_steps=25,
                                          gamma=1.0)
        
        best_state, best_metrics = train_model(model, weighted_train_loader, val_loader, 
                                               criterion, optimizer, scheduler, device, args.num_epochs, 
                                               writer, fold_idx - 1, mode, root, exp_name)
        fold_results.append(best_metrics["val_balanced_accuracy"])
        best_metrics_all.append(best_metrics)
        executed_folds.append(fold_idx)

        # 체크포인트 및 metrics JSON 저장
        save_path = f"{root}/ckpt/cp_{exp_name}/fold_{fold_idx}_best.pt"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(best_state, save_path)
        metrics_save_path = f"{root}/ckpt/cp_{exp_name}/fold_{fold_idx}_best_metrics.json"
        with open(metrics_save_path, 'w') as f:
            json.dump(best_metrics, f, indent=4)
        print(f"Fold {fold_idx} best validation balanced accuracy: {best_metrics['val_balanced_accuracy']:.4f} (saved to {save_path} and {metrics_save_path})")
        writer.close()
        
        # GPU 메모리 해제
        del model
        torch.cuda.empty_cache()
    
    print("\nCross-validation results:")
    for fold_id, acc in zip(executed_folds, fold_results):
        print(f"Fold {fold_id}: {acc:.4f}")
    if fold_results:
        print("Average Validation Balanced Accuracy:", np.mean(fold_results))
    else:
        raise RuntimeError("No folds were executed. Check start_fold/end_fold settings.")
    
    # 전체 fold의 best metrics JSON 저장 (optional)
    all_metrics_path = f"{root}/ckpt/cp_{exp_name}/all_folds_best_metrics.json"
    os.makedirs(os.path.dirname(all_metrics_path), exist_ok=True)
    with open(all_metrics_path, 'w') as f:
        json.dump(best_metrics_all, f, indent=4)
    print(f"All fold metrics saved to {all_metrics_path}")


if __name__ == '__main__':
    # 테스트용 예시 experiment_config (실제 train.py에서 전달됨)
    experiment_config = {
        "mode": "pd_vs_hc",
        "channel_filter": "Both",
        "experiment": "e",
        "data": "movement",
        "exp_name": "exp_sample",
        "root": "./results"
    }
    # args 모방 (예: argparse에서 전달받은 인자)
    class Args:
        batch_size = 4
        lr = 1e-3
        num_epochs = 10
        image_size = 112
        num_workers = 0
        mode = "pd_vs_hc"
        cv_splits = 5
        start_fold = 1
        end_fold = 5
        use_augmentation = False
    args = Args()
    integrated_training(experiment_config, args=args)
