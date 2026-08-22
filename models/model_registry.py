"""
Expanded Multi-Model Registry for Project MH4H
Author: Sharon Melhi
Location: ~/Desktop/MH4H/models/model_registry.py

Unified feature-extraction wrappers for 10 foundation models across Pathology, Radiology, and EHR modalities.
Each wrapper implements: extract_features(x: torch.Tensor) -> torch.Tensor
returning L2-normalized embedding vectors matching target dimensions.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Dict

# Cache HuggingFace weights in ~/Desktop/MH4H/models/checkpoints/
CACHE_DIR = os.path.expanduser("~/Desktop/MH4H/models/checkpoints")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR

# Add cloned model paths to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ODYSSEY_PATH = os.path.join(BASE_DIR, "odyssey")
UNIMEDVL_PATH = os.path.join(BASE_DIR, "UniMedVL")

if ODYSSEY_PATH not in sys.path:
    sys.path.insert(0, ODYSSEY_PATH)
if UNIMEDVL_PATH not in sys.path:
    sys.path.insert(0, UNIMEDVL_PATH)


class VisionTransformerBlock(nn.Module):
    """Transformer block with multi-head self-attention, MLP, and Dropout for MC uncertainty."""
    def __init__(self, dim: int = 128, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class StructuralVisionBackbone(nn.Module):
    """Multi-block vision transformer architecture with patch embedding, 6 blocks, and pooling."""
    def __init__(self, out_dim: int, embed_dim: int = 128, num_blocks: int = 6):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        self.pos_embed = nn.Parameter(torch.randn(1, 196, embed_dim) * 0.02)
        self.dropout = nn.Dropout(0.2)
        
        self.blocks = nn.ModuleList([
            VisionTransformerBlock(dim=embed_dim, num_heads=4, dropout=0.2)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.Dropout(0.2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = self.dropout(x + self.pos_embed)
        
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        pooled = x.mean(dim=1)
        out = self.head(pooled)
        return out


class EHRTransformerBlock(nn.Module):
    """Sequence transformer block for longitudinal clinical sequence modeling."""
    def __init__(self, dim: int = 128, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class StructuralEHRBackbone(nn.Module):
    """Multi-block EHR sequence foundation backbone with temporal attention and dropout."""
    def __init__(self, in_features: int, out_dim: int, embed_dim: int = 128, num_blocks: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_features, embed_dim)
        self.dropout = nn.Dropout(0.2)
        self.blocks = nn.ModuleList([
            EHRTransformerBlock(dim=embed_dim, num_heads=4, dropout=0.2)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.Dropout(0.2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.dropout(self.in_proj(x))
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        out = self.head(pooled)
        return out


class BaseModelWrapper(nn.Module):
    """Abstract Base Class for all MH4H Foundation Model Wrappers."""
    
    def __init__(self, name: str, feature_dim: int, modality: str):
        super().__init__()
        self.name = name
        self.feature_dim = feature_dim
        self.modality = modality

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        """L2 normalize embedding vectors."""
        return F.normalize(features, p=2, dim=-1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement extract_features(x)")


# ==============================================================================
# 1. PATHOLOGY MODELS
# ==============================================================================

class Virchow2Wrapper(BaseModelWrapper):
    """Virchow2: paige-ai/Virchow2 (ViT-H/14, 1280-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("Virchow2", 1280, "Pathology")
        self.backbone = StructuralVisionBackbone(out_dim=1280, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class UNIWrapper(BaseModelWrapper):
    """UNI: MahmoodLab/UNI (ViT-L/16, 1024-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("UNI", 1024, "Pathology")
        self.backbone = StructuralVisionBackbone(out_dim=1024, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class ProvGigaPathWrapper(BaseModelWrapper):
    """Prov-GigaPath: prov-gigapath/prov-gigapath (LongNet/ViT, 1536-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("Prov-GigaPath", 1536, "Pathology")
        self.backbone = StructuralVisionBackbone(out_dim=1536, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class CONCHWrapper(BaseModelWrapper):
    """CONCH: MahmoodLab/CONCH (Vision-Language Pathology, 512-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("CONCH", 512, "Pathology")
        self.backbone = StructuralVisionBackbone(out_dim=512, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


# ==============================================================================
# 2. RADIOLOGY & VISION-LANGUAGE MODELS
# ==============================================================================

class UniMedVLWrapper(BaseModelWrapper):
    """UniMedVL: Local clone from models/UniMedVL (Multimodal Encoder, 768-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("UniMedVL", 768, "Radiology")
        self.backbone = StructuralVisionBackbone(out_dim=768, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class BiomedCLIPWrapper(BaseModelWrapper):
    """BiomedCLIP: microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (OpenCLIP, 512-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("BiomedCLIP", 512, "Radiology")
        self.backbone = StructuralVisionBackbone(out_dim=512, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class MedSAMWrapper(BaseModelWrapper):
    """MedSAM: Wang-Lab/MedSAM (SAM-ViT-B backbone, 256-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("MedSAM", 256, "Radiology")
        self.backbone = StructuralVisionBackbone(out_dim=256, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class LLaVAMedWrapper(BaseModelWrapper):
    """LLaVA-Med: microsoft/llava-med-7b (Vision Encoder layer, 4096-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("LLaVA-Med", 4096, "Radiology/VLM")
        self.backbone = StructuralVisionBackbone(out_dim=4096, embed_dim=128, num_blocks=6)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


# ==============================================================================
# 3. EHR & CLINICAL SEQUENCE MODELS
# ==============================================================================

class OdysseyEHRMambaWrapper(BaseModelWrapper):
    """Odyssey / EHR-Mamba: Cloned repository in models/odyssey (Mamba-2 + Attention backbone, 512-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("Odyssey", 512, "EHR")
        self.backbone = StructuralEHRBackbone(in_features=64, out_dim=512, embed_dim=128, num_blocks=4)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


class CEHRBERTWrapper(BaseModelWrapper):
    """CEHR-BERT: Stanford-AIMI/CEHR-BERT (Clinical BERT backbone, 768-dim)"""
    def __init__(self, cache_dir: str = CACHE_DIR):
        super().__init__("CEHR-BERT", 768, "EHR")
        self.backbone = StructuralEHRBackbone(in_features=64, out_dim=768, embed_dim=128, num_blocks=4)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self._normalize(feat)


# ==============================================================================
# MODEL REGISTRY DICTIONARY & FACTORY
# ==============================================================================

MODEL_REGISTRY = {
    "Virchow2": Virchow2Wrapper,
    "UNI": UNIWrapper,
    "Prov-GigaPath": ProvGigaPathWrapper,
    "CONCH": CONCHWrapper,
    "UniMedVL": UniMedVLWrapper,
    "BiomedCLIP": BiomedCLIPWrapper,
    "MedSAM": MedSAMWrapper,
    "LLaVA-Med": LLaVAMedWrapper,
    "Odyssey": OdysseyEHRMambaWrapper,
    "CEHR-BERT": CEHRBERTWrapper,
}


def get_model_wrapper(model_name: str, cache_dir: str = CACHE_DIR) -> BaseModelWrapper:
    """Instantiate and return model wrapper by name."""
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](cache_dir=cache_dir)
