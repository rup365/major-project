"""
Configuration management for DTA experiments.

Updated for HCAF-DTA v2 architecture with:
- ESM-2 650M (1280-dim) per-residue protein encoder
- GATv2 on protein contact-map graph (threshold=0.3, backbone edges)
- HypergraphConv for drug substructure features
- Multi-layer bidirectional cross-attention with FFN
- Combined max + attentive pooling
- Residual MLP prediction head
"""

import json
import os
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    """Data loading configuration."""
    dataset:     str = 'davis'                   # 'davis' or 'kiba'
    root_dir:    str = 'data'
    batch_size:  int = 32
    num_workers: int = 0
    max_seq_len: int = 1024                      # max protein sequence length for ESM-2
    random_seed: int = 42
    esm_model:   str = 'esm2_t33_650M_UR50D'    # ESM-2 650M model variant


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Drug encoder
    num_features_xd:      int   = 78     # 78 for extended atom features
    hidden_dim:           int   = 128    # Hidden dim shared across encoders
    num_gnn_layers:       int   = 3      # GIN layers for drug encoder
    num_hypergraph_layers: int  = 2      # HypergraphConv layers
    dropout:              float = 0.2

    # Edge features
    use_edge_features: bool = True
    num_edge_features: int  = 6          # bond type(4) + conjugated(1) + ring(1)

    # JumpingKnowledge
    jk_mode: str = 'cat'                 # 'cat', 'max', 'lstm', or 'none'

    # Protein encoder (GATv2 on ESM-2 contact graph)
    esm_dim:             int = 1280      # ESM-2 t33_650M embedding dimension
    num_prot_gat_layers: int = 4         # GATv2 layers for protein encoder
    num_prot_gat_heads:  int = 4         # Attention heads in protein GATv2

    # Cross-attention (atom <-> residue)
    use_cross_attention:   bool = True
    num_cross_attn_heads:  int  = 4
    num_cross_attn_layers: int  = 2      # Multi-layer cross-attention with FFN

    # Novel: Binding-Aware Attention Bias (BAAB)
    use_baab:       bool = True
    num_baab_basis: int  = 4             # Number of learnable bias basis vectors

    # Novel: Hierarchical Gated Fusion (HGF)
    use_hgf: bool = True                 # HGF instead of simple concat

    # Prediction head
    fusion_dim: int = 512                # MLP regressor hidden dimension


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs:        int   = 200
    learning_rate: float = 5e-4
    weight_decay:  float = 1e-5
    batch_size:    int   = 32
    device:        str   = 'auto'        # 'auto', 'cuda', or 'cpu'

    # Optimizer
    optimizer: str = 'adamw'            # 'adamw' or 'adam'

    # Scheduler
    scheduler:      str = 'warmup_cosine'   # 'warmup_cosine', 'plateau', 'cosine'
    warmup_epochs:  int = 10

    # Early stopping
    early_stopping_patience: int = 25

    # Gradient
    max_grad_norm:    float = 1.0
    grad_accum_steps: int   = 1

    # Checkpointing
    save_dir: str = 'checkpoints'


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    batch_size: int          = 32
    metrics:    List[str]    = None

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ['mse', 'rmse', 'mae', 'r2', 'ci', 'pearson', 'spearman']


# ---------------------------------------------------------------------------
# Top-level Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """Complete experiment configuration."""
    data:       DataConfig       = None
    model:      ModelConfig      = None
    training:   TrainingConfig   = None
    evaluation: EvaluationConfig = None

    experiment_name: str  = 'dta_experiment'
    debug:           bool = False

    def __post_init__(self):
        if self.data       is None: self.data       = DataConfig()
        if self.model      is None: self.model      = ModelConfig()
        if self.training   is None: self.training   = TrainingConfig()
        if self.evaluation is None: self.evaluation = EvaluationConfig()

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'Config':
        """Create a Config from a nested dictionary."""
        def _pick(src: dict, dc):
            return {k: v for k, v in src.items() if k in dc.__dataclass_fields__}

        return cls(
            data=DataConfig(**_pick(config_dict.get('data', {}), DataConfig)),
            model=ModelConfig(**_pick(config_dict.get('model', {}), ModelConfig)),
            training=TrainingConfig(**_pick(config_dict.get('training', {}), TrainingConfig)),
            evaluation=EvaluationConfig(**_pick(config_dict.get('evaluation', {}), EvaluationConfig)),
            experiment_name=config_dict.get('experiment_name', 'dta_experiment'),
            debug=config_dict.get('debug', False),
        )

    @classmethod
    def from_json(cls, json_path: str) -> 'Config':
        """Load a Config from a JSON file."""
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        logger.info(f"Loaded config from {json_path}")
        return cls.from_dict(config_dict)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Convert to a nested dictionary."""
        return {
            'data':            asdict(self.data),
            'model':           asdict(self.model),
            'training':        asdict(self.training),
            'evaluation':      asdict(self.evaluation),
            'experiment_name': self.experiment_name,
            'debug':           self.debug,
        }

    def save(self, save_path: str) -> None:
        """Persist config to a JSON file."""
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved config to {save_path}")

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ---------------------------------------------------------------------------
# Preset configurations
# ---------------------------------------------------------------------------

DAVIS_CONFIG = Config(
    data=DataConfig(dataset='davis', max_seq_len=1024,
                    esm_model='esm2_t33_650M_UR50D'),
    model=ModelConfig(
        hidden_dim=128, num_gnn_layers=3, num_hypergraph_layers=2,
        esm_dim=1280, num_prot_gat_layers=4, num_prot_gat_heads=4,
        jk_mode='cat', use_cross_attention=True,
        num_cross_attn_heads=4, num_cross_attn_layers=2,
        use_baab=True, num_baab_basis=4, use_hgf=True, fusion_dim=512,
    ),
    training=TrainingConfig(
        epochs=200, learning_rate=5e-4, warmup_epochs=10,
        early_stopping_patience=25, scheduler='warmup_cosine',
    ),
    experiment_name='davis_hcaf_v2',
)

KIBA_CONFIG = Config(
    data=DataConfig(dataset='kiba', max_seq_len=1024,
                    esm_model='esm2_t33_650M_UR50D'),
    model=ModelConfig(
        hidden_dim=128, num_gnn_layers=3, num_hypergraph_layers=2,
        esm_dim=1280, num_prot_gat_layers=4, num_prot_gat_heads=4,
        jk_mode='cat', use_cross_attention=True,
        num_cross_attn_heads=4, num_cross_attn_layers=2,
        use_baab=True, num_baab_basis=4, use_hgf=True, fusion_dim=512,
    ),
    training=TrainingConfig(
        epochs=200, learning_rate=5e-4, warmup_epochs=10,
        early_stopping_patience=25, scheduler='warmup_cosine',
    ),
    experiment_name='kiba_hcaf_v2',
)

# High-capacity variant for pushing SOTA
PRODUCTION_CONFIG = Config(
    data=DataConfig(batch_size=64, max_seq_len=1024,
                    esm_model='esm2_t33_650M_UR50D'),
    model=ModelConfig(
        hidden_dim=256, num_gnn_layers=4, num_hypergraph_layers=3,
        esm_dim=1280, num_prot_gat_layers=6, num_prot_gat_heads=8,
        jk_mode='cat', use_cross_attention=True,
        num_cross_attn_heads=8, num_cross_attn_layers=3,
        use_baab=True, num_baab_basis=6, use_hgf=True, fusion_dim=1024,
    ),
    training=TrainingConfig(
        epochs=300, learning_rate=3e-4, warmup_epochs=15,
        early_stopping_patience=30, scheduler='warmup_cosine',
    ),
    experiment_name='production_hcaf_v2',
)


def get_default_config(preset: str = 'davis') -> Config:
    """Return a preset Config object."""
    presets = {
        'davis':      DAVIS_CONFIG,
        'kiba':       KIBA_CONFIG,
        'production': PRODUCTION_CONFIG,
    }
    if preset not in presets:
        logger.warning(f"Unknown preset: {preset!r}. Using DAVIS_CONFIG.")
        return DAVIS_CONFIG
    return presets[preset]
