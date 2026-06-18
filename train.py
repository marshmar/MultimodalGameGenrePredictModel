import os
import torch
import json
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, classification_report, hamming_loss
import numpy as np

# 모델 모듈 임포트
from dataset import MultimodalGameDataset
from model import MultimodalGameClassifier

# 하이퍼파라미터 및 실험 모드 세팅
CONFIG = {
    # "image_cnn", "image_vit", "audio_cnn", "audio_ast", "concat_cnn_cnn", "concat_vit_ast", "attention_vit_ast", "attention_cnn_cnn"
    "mode": "attention_vit_ast", 
    
    "csv_path": "./data/labels.csv",   # 데이터셋 CSV 파일 경로
    "image_dir": "./data/images",      # 게임 표지 이미지 폴더 경로
    "music_dir": "./data/audios",       # 타이틀 음악 mp3 폴더 경로
    
    "batch_size": 8,                  
    "epochs": 25,
    "lr": 5e-5,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

def train_epoch(model, dataloader, criterion, optimizer, device):   
    """모델을 한 에폭 동안 학습시키는 함수"""
    model.train()
    running_loss = 0.0
    processed_samples = 0

    # dataloader에서 배치 단위로 이미지, 오디오, 레이블을 가져와서 학습 진행
    for batch_idx, (images, audios, labels) in enumerate(dataloader):
        try:
            images = images.to(device)
            audios = audios.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()   
            
            # 순전파
            outputs = model(image=images, audio=audios)
            loss = criterion(outputs, labels)
            
            # 역전파
            loss.backward()
            
            # Gradient Clipping 추가 (10에폭 근처에서 발생하는 모델 붕괴/터짐 방지 치트키)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 가중치 업데이트
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            processed_samples += images.size(0)
            
            if(batch_idx + 1) % 10 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(dataloader)}] - Loss: {loss.item():.4f}")

        except Exception as e:
            print(f"\n배치 {batch_idx} 처리 중 에러 발생하여 continue {e}")
            continue
            
    return running_loss / processed_samples if processed_samples > 0 else 0.0

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, genre_names, threshold=0.3):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    processed_samples = 0
    
    for images, audios, labels in dataloader:
        try:
            images = images.to(device)
            audios = audios.to(device)
            labels = labels.to(device).float()
            
            # 모델 출력: logits
            logits = model(image=images, audio=audios)

            # BCEWithLogitsLoss는 logits를 그대로 받음
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            processed_samples += images.size(0)
            
            # 평가할 때만 sigmoid로 확률 변환
            probs = torch.sigmoid(logits)

            # threshold 기준으로 0/1 예측
            preds = (probs > threshold).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        except Exception as e:
            print(f"평가 중 에러 발생: {e}")
            continue
            
    if processed_samples == 0:
        return 0.0, 0.0, 0.0, 0.0, np.array([]), np.array([]), np.array([])
        
    avg_loss = running_loss / processed_samples
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)
    
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average='micro', zero_division=0)

    # 장르별 F1 Score
    per_genre_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

    true_counts = all_labels.sum(axis=0)
    pred_counts = all_preds.sum(axis=0)
    correct_counts = (all_labels * all_preds).sum(axis=0)

    print("  장르별 예측 분석:")
    for genre, true_c, pred_c, correct_c, f1 in zip(
        genre_names, true_counts, pred_counts, correct_counts, per_genre_f1
    ):
        print(
            f"    {genre}: "
            f"정답 {int(true_c)}개 | "
            f"예측 {int(pred_c)}개 | "
            f"정답&예측 {int(correct_c)}개 | "
            f"F1 {f1:.4f}"
        )

    print("  장르별 출력 확률 분석:")
    for i, genre in enumerate(genre_names):
        probs = all_probs[:, i]
        print(
            f"    {genre}: "
            f"min {probs.min():.4f} | "
            f"mean {probs.mean():.4f} | "
            f"max {probs.max():.4f}"
        )

    # Hamming Loss
    h_loss = hamming_loss(all_labels, all_preds)
    
    return avg_loss, macro_f1, micro_f1, h_loss, per_genre_f1, all_labels, all_preds


def main():
    print(f"========== 현재 실험 모드: {CONFIG['mode']} ==========")
    print(f"연산 장치: {CONFIG['device']}")
    
    full_dataset = MultimodalGameDataset(
        csv_path=CONFIG["csv_path"],
        image_dir=CONFIG["image_dir"],
        music_dir=CONFIG["music_dir"],
        mode=CONFIG["mode"]
    )
    
    # 8:2로 데이터셋 분할(랜덤 시드 고정)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # 데이터셋을 학습에 사용할 수 있는 형태로 로드
    # shuffle: 학습 데이터를 매 epoch마다 섞을지 정하는 옵션, drop_last: 마지막 배치가 batch_size보다 작은 경우 버릴지 정하는 옵션
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True) 
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
    
    genre_names = full_dataset.genre_columns
    num_genres = len(genre_names)
    
    # 모델 선언
    model = MultimodalGameClassifier(num_genres=num_genres, mode=CONFIG["mode"])
    model = model.to(CONFIG["device"])
    
    # 손실 함수 선언
    labels_np = full_dataset.df[genre_names].values
    pos_counts = labels_np.sum(axis=0)
    neg_counts = len(labels_np) - pos_counts

    pos_weight = torch.tensor(
        neg_counts / (pos_counts + 1e-6),
        dtype=torch.float32
    ).to(CONFIG["device"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 옵티마이저 선언
    # AdamW는 Adam의 변형으로, 가중치 감쇠(Weight Decay)를 효과적으로 적용하여 과적합을 방지하는 데 도움을 줌. 
    # 특히 작은 데이터셋에서 모델이 너무 복잡해지는 것을 방지하는 데 유용.
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    
    # [수정] 스케줄러는 루프 바깥에서 단 한 번만 선언해야 합니다.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    
    # [수정] Early Stopping 카운터 변수는 루프 바깥에 배치해야 정상 누적됩니다.
    best_macro_f1 = 0.0
    patience = 5
    no_improve = 0
    checkpoint_name = f"best_model_{CONFIG['mode']}.pth"
    best_metrics_json = f"best_metrics_{CONFIG['mode']}.json"
    best_metrics_txt = f"best_metrics_{CONFIG['mode']}.txt"
    eval_threshold = 0.3

    # 학습 루프 돌입
    for epoch in range(1, CONFIG["epochs"] + 1):
        print(f"Epoch [{epoch}/{CONFIG['epochs']}] 진입")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, CONFIG["device"])
        scheduler.step()  # 에폭 종료 후 학습률 조정
        
        val_loss, val_macro, val_micro, val_hamming, per_genre_f1, val_labels, val_preds = evaluate(
            model,
            val_loader,
            criterion,
            CONFIG["device"],
            genre_names,
            threshold=eval_threshold
        )
        
        print(f"Epoch [{epoch}/{CONFIG['epochs']}] 완료")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Macro F1: {val_macro:.4f} | Val Micro F1: {val_micro:.4f}")
        print(f"  Val Hamming Loss: {val_hamming:.4f}")

        print("  장르별 F1 Score:")
        for genre, score in zip(genre_names, per_genre_f1):
            print(f"    {genre}: {score:.4f}")
        
        # Early Stopping 및 모델 저장 논리 정상 작동 조율
        if val_macro > best_macro_f1:
            best_macro_f1 = val_macro
            no_improve = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_macro_f1": best_macro_f1,
                "mode": CONFIG["mode"],
                "threshold": eval_threshold,
                "val_loss": val_loss,
                "val_micro_f1": val_micro,
                "val_hamming_loss": val_hamming,
            }, checkpoint_name)

            save_best_metrics(
                save_path_json=best_metrics_json,
                save_path_txt=best_metrics_txt,
                mode=CONFIG["mode"],
                epoch=epoch,
                threshold=eval_threshold,
                train_loss=train_loss,
                val_loss=val_loss,
                val_macro=val_macro,
                val_micro=val_micro,
                val_hamming=val_hamming,
                genre_names=genre_names,
                per_genre_f1=per_genre_f1
            )

            print(f" 최고 성능 갱신하여 모델 저장 (Best Macro F1: {best_macro_f1:.4f})")
            print(f" 최고 성능 지표 저장 완료: {best_metrics_json}, {best_metrics_txt}")
        else:
            no_improve += 1
            print(f" 성능 개선 없음 (Early Stopping: {no_improve}/{patience})")
            if no_improve >= patience:
                print(f"{patience} epoch 동안 Macro F1 개선이 없어 학습 종료.")
                break
                
    print("\n최종 평가 결과: \n")
    if os.path.exists(checkpoint_name):
        model.load_state_dict(torch.load(checkpoint_name)["model_state_dict"])
    
    final_loss, final_macro, final_micro, final_hamming, final_per_genre_f1, final_labels, final_preds = evaluate(
        model,
        val_loader,
        criterion,
        CONFIG["device"],
        genre_names,
        threshold=eval_threshold
    )
    
    print(f"\n{CONFIG['mode']}: 최종 평가 결과")
    print(f"  Final Loss: {final_loss:.4f}")
    print(f"  Final Macro F1: {final_macro:.4f}")
    print(f"  Final Micro F1: {final_micro:.4f}")
    print(f"  Final Hamming Loss: {final_hamming:.4f}")

    print("  최종 장르별 F1 Score:")
    for genre, score in zip(genre_names, final_per_genre_f1):
        print(f"    {genre}: {score:.4f}")

    print(f"\n{CONFIG['mode']}: 장르별 상세 평가지표 리포트:")
    print(classification_report(final_labels, final_preds, target_names=genre_names, zero_division=0))
    print(f"최종 저장된 모델의 최고 Macro F1-Score: {best_macro_f1:.4f}")
    print("-------------------------------------------------\n")

def save_best_metrics(
    save_path_json,
    save_path_txt,
    mode,
    epoch,
    threshold,
    train_loss,
    val_loss,
    val_macro,
    val_micro,
    val_hamming,
    genre_names,
    per_genre_f1
):
    """최고 성능 갱신 시 평가 지표를 json/txt로 저장하는 함수"""

    per_genre_dict = {
        genre: float(score)
        for genre, score in zip(genre_names, per_genre_f1)
    }

    result = {
        "mode": mode,
        "best_epoch": int(epoch),
        "threshold": float(threshold),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "val_macro_f1": float(val_macro),
        "val_micro_f1": float(val_micro),
        "val_hamming_loss": float(val_hamming),
        "per_genre_f1": per_genre_dict
    }

    # JSON 저장
    with open(save_path_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    # TXT 저장
    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write(f"========== Best Model Metrics ==========\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Best Epoch: {epoch}\n")
        f.write(f"Threshold: {threshold}\n\n")

        f.write(f"Train Loss: {train_loss:.4f}\n")
        f.write(f"Val Loss: {val_loss:.4f}\n")
        f.write(f"Val Macro F1: {val_macro:.4f}\n")
        f.write(f"Val Micro F1: {val_micro:.4f}\n")
        f.write(f"Val Hamming Loss: {val_hamming:.4f}\n\n")

        f.write("장르별 F1 Score:\n")
        for genre, score in zip(genre_names, per_genre_f1):
            f.write(f"  {genre}: {score:.4f}\n")

if __name__ == "__main__": 
    main()
