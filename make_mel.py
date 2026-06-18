import os
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# =========================
# 경로 설정
# =========================
MUSIC_DIR = "data/audios"      # mp3 파일들이 있는 폴더
OUTPUT_DIR = "data/mel_unity" # Unity에 넣을 mel 이미지 저장 폴더

SUPPORTED_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}


# =========================
# 학습 코드와 맞춘 설정
# =========================
SR = 22050
DURATION = 60
N_MELS = 128
OUTPUT_SIZE = (224, 224)


def make_mel_image(audio_path: Path, output_path: Path):
    try:
        # 1. 학습 코드와 동일하게 오디오 로드
        audio, sr = librosa.load(
            audio_path,
            sr=SR,
            duration=DURATION
        )

        # 2. Mel Spectrogram 생성
        # 학습 코드에서 n_fft, hop_length를 따로 안 줬으므로 librosa 기본값 사용
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_mels=N_MELS
        )

        # 3. dB 변환
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # 4. 학습 코드와 동일하게 min-max normalization
        mel_min = mel_db.min()
        mel_max = mel_db.max()

        if (mel_max - mel_min) > 0:
            mel_db = (mel_db - mel_min) / (mel_max - mel_min)
        else:
            mel_db = np.zeros_like(mel_db)

        # 5. 학습 코드와 동일하게 torch interpolate
        # shape: [H, W] -> [1, 1, H, W]
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        mel_tensor = F.interpolate(
            mel_tensor,
            size=OUTPUT_SIZE,
            mode="bilinear",
            align_corners=False
        )

        # shape: [1, 1, 224, 224] -> [224, 224]
        mel_224 = mel_tensor.squeeze(0).squeeze(0).numpy()

        # 6. 0~1 값을 0~255 grayscale 이미지로 저장
        mel_img = np.clip(mel_224 * 255.0, 0, 255).astype(np.uint8)

        # 7. RGB 3채널로 저장
        # 학습 코드의 mel_tensor.repeat(3, 1, 1)에 대응
        rgb_img = np.stack([mel_img, mel_img, mel_img], axis=-1)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        image = Image.fromarray(rgb_img, mode="RGB")
        image.save(output_path)

        print(f"[OK] {audio_path.name} -> {output_path}")

    except Exception as e:
        print(f"[FAIL] {audio_path} 변환 실패: {e}")


def main():
    music_dir = Path(MUSIC_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not music_dir.exists():
        print(f"[ERROR] 음악 폴더가 없습니다: {music_dir}")
        return

    audio_files = [
        p for p in music_dir.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTS
    ]

    print(f"변환 대상 오디오 수: {len(audio_files)}")

    for audio_path in audio_files:
        relative_path = audio_path.relative_to(music_dir)

        # 예: 12345.mp3 -> 12345.png
        output_path = output_dir / relative_path.with_suffix(".png")

        make_mel_image(audio_path, output_path)

    print("전체 Mel 이미지 변환 완료")


if __name__ == "__main__":
    main()