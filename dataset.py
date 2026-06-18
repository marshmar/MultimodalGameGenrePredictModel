# dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import librosa
import numpy as np
import torchvision.transforms as transforms

class MultimodalGameDataset(Dataset):
    def __init__(self, csv_path, image_dir, music_dir, mode="concat_cnn_cnn"):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.music_dir = music_dir
        self.mode = mode
        self.genre_columns = self.df.columns[1:].tolist()

        # appid가 123.0처럼 float로 읽히는 문제 방지
        self.df["appid"] = self.df["appid"].astype(str)

        # 혹시 123.0 형태라면 123으로 변환
        self.df["appid"] = self.df["appid"].str.replace(".0", "", regex=False)

        self.df = self.df[self.df["appid"].apply(self._has_required_files)].reset_index(drop=True)

        print(f"({mode} 모드) -> 사용 가능 데이터: {len(self.df)}개")
        
        if len(self.df) == 0:
            print("사용 가능한 데이터 없음.")
            print(f"image_dir: {self.image_dir}")
            print(f"music_dir: {self.music_dir}")

        if "vit" in mode or "ast" in mode:
            self.image_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.image_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def _has_required_files(self, appid):
        image_path = os.path.join(self.image_dir, f"{appid}.jpg")
        music_path = os.path.join(self.music_dir, f"{appid}.mp3")

        if self.mode.startswith("image"):
            return os.path.exists(image_path)

        if self.mode.startswith("audio"):
            return os.path.exists(music_path)

        # concat, attention 같은 멀티모달 모드는 둘 다 필요
        return os.path.exists(image_path) and os.path.exists(music_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        appid = row["appid"]

        image_tensor = torch.zeros(3, 224, 224)
        mel_tensor = torch.zeros(3, 224, 224)

        # 이미지 사용하는 모드
        if self.mode.startswith("image") or "concat" in self.mode or "attention" in self.mode:
            image_path = os.path.join(self.image_dir, f"{appid}.jpg")
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.image_transform(image)

        # 오디오 사용하는 모드에서만 오디오 로드
        if self.mode.startswith("audio") or "concat" in self.mode or "attention" in self.mode:
            music_path = os.path.join(self.music_dir, f"{appid}.mp3")

            if "ast" in self.mode:
                audio, sr = librosa.load(music_path, sr=16000, offset=0.0, duration=60.0)
                mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, hop_length=256)
                mel_db = librosa.power_to_db(mel, ref=np.max)

                mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                mel_tensor = torch.nn.functional.interpolate(
                    mel_tensor,
                    size=(128, 1024),
                    mode="bilinear",
                    align_corners=False
                ).squeeze(0).squeeze(0)

                mel_tensor = mel_tensor.T

            else:
                audio, sr = librosa.load(music_path, sr=22050, duration=60)
                mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
                mel_db = librosa.power_to_db(mel, ref=np.max)

                mel_min, mel_max = mel_db.min(), mel_db.max()
                if (mel_max - mel_min) > 0:
                    mel_db = (mel_db - mel_min) / (mel_max - mel_min)
                else:
                    mel_db = np.zeros_like(mel_db)

                mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                mel_tensor = torch.nn.functional.interpolate(
                    mel_tensor,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                ).squeeze(0)

                mel_tensor = mel_tensor.repeat(3, 1, 1)

        label = torch.tensor(row[self.genre_columns].values.astype(float), dtype=torch.float32)

        return image_tensor, mel_tensor, label