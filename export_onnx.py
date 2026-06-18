import torch
import pandas as pd

from model import MultimodalGameClassifier


def export_to_onnx():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 장르 개수 설정
    csv_path = "data/labels.csv"

    df = pd.read_csv(csv_path)
    genre_columns = df.columns[1:].tolist()
    num_genres = len(genre_columns)

    print("장르 목록:", genre_columns)
    print("장르 개수:", num_genres)

    # 모델 생성
    mode = "attention_vit_ast"

    model = MultimodalGameClassifier(
        num_genres=num_genres,
        mode=mode
    ).to(device)

    # 학습된 가중치 로드
    checkpoint_path = "best_model_attention_vit_ast.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # 더미 입력 생성
    dummy_image = torch.randn(1, 3, 224, 224).to(device)
    #dummy_audio = torch.randn(1, 3, 224, 224).to(device)
    dummy_audio = torch.randn(1, 1024, 128).to(device)

    # onnx로 변환
    onnx_path = "game_genre_attention_vit_ast.onnx"

    torch.onnx.export(
        model,
        (dummy_image, dummy_audio),
        onnx_path,
        input_names=["image", "audio"],
        output_names=["genre_logits"],
        opset_version=15,
        dynamic_axes={
            "image": {0: "batch_size"},
            "audio": {0: "batch_size"},
            "genre_logits": {0: "batch_size"}
        },
        dynamo=False
    )

    print(f"ONNX 변환 완료: {onnx_path}")


if __name__ == "__main__":
    export_to_onnx()