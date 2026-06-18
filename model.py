import torch
import torch.nn as nn
import timm
from transformers import ASTModel

class CrossAttentionFusion(nn.Module):
    """이미지(Q)와 오디오(K,V) 간의 관계를 학습하는 모델"""
    def __init__(self, d_model=768, nhead=8):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, query, key, value):
        attn_output, _ = self.cross_attention(query, key, value)
        return self.norm(query + attn_output)


class MultimodalGameClassifier(nn.Module):
    def __init__(self, num_genres, mode="concat_cnn_cnn"):
        super().__init__()
        self.mode = mode
        
        # 이미지 모델 설정
        if mode in ["image_cnn", "concat_cnn_cnn", "attention_cnn_cnn"]:
            self.image_encoder = timm.create_model(
                "convnextv2_tiny",
                pretrained=True,
                num_classes=0
            )

        elif mode in ["image_vit", "concat_vit_ast", "attention_vit_ast"]:
            self.image_encoder = timm.create_model(
                "vit_base_patch16_224",
                pretrained=True,
                num_classes=0
            )

        # 오디오 모델 설정
        if mode in ["audio_cnn", "concat_cnn_cnn", "attention_cnn_cnn"]:
            self.audio_encoder = timm.create_model(
                "convnextv2_tiny",
                pretrained=True,
                num_classes=0
            )

        elif mode in ["audio_ast", "concat_vit_ast", "attention_vit_ast"]:
            self.audio_encoder = ASTModel.from_pretrained(
                "MIT/ast-finetuned-audioset-10-10-0.4593"
            )

        # 융합층 구성
        if mode in ["image_cnn", "image_vit", "audio_cnn", "audio_ast"]:
            in_features = 768

        elif mode in ["concat_cnn_cnn", "concat_vit_ast"]:
            in_features = 1536

        elif mode in ["attention_vit_ast", "attention_cnn_cnn"]:
            self.cross_attention = CrossAttentionFusion(d_model=768, nhead=8)
            in_features = 768

        self.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_genres),
        )
        
        print(f"'{mode}' 빌드 성공. 입력 차원: {in_features}")
    
    def forward(self, image=None, audio=None):
        # 이미지 단독 실험
        if self.mode in ["image_cnn", "image_vit"]:
            feat = self.image_encoder(image)
            return self.classifier(feat)
            
        # 오디오 단독 실험
        elif self.mode in ["audio_cnn", "audio_ast"]:
            if self.mode == "audio_cnn":
                feat = self.audio_encoder(audio)
            else:
                feat = self.audio_encoder(audio).pooler_output

            return self.classifier(feat)
            
        # Concat 실험
        elif self.mode in ["concat_cnn_cnn", "concat_vit_ast"]:
            v_feat = self.image_encoder(image)

            if self.mode == "concat_cnn_cnn":
                a_feat = self.audio_encoder(audio)
            else:
                a_feat = self.audio_encoder(audio).pooler_output
                
            fused_feat = torch.cat([v_feat, a_feat], dim=-1)
            return self.classifier(fused_feat)
            
        # Attention 실험
        elif self.mode in ["attention_vit_ast", "attention_cnn_cnn"]:
            v_feat = self.image_encoder(image)

            if self.mode == "attention_cnn_cnn":
                a_feat = self.audio_encoder(audio)
            else:
                a_feat = self.audio_encoder(audio).pooler_output
            
            # 이미지 기준 Cross Attention
            q = v_feat.unsqueeze(1)  # [B, 1, 768]
            k = a_feat.unsqueeze(1)  # [B, 1, 768]
            v = a_feat.unsqueeze(1)  # [B, 1, 768]
            
            fused_feat = self.cross_attention(q, k, v).squeeze(1)  # [B, 768]
            return self.classifier(fused_feat)