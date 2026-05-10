"""
Training pipeline for HCAF-DTA v2 DeepDTA model.

v2 improvements:
- Length-bucketed batching to reduce padding waste
- ESM-2 650M (1280-dim) support
- num_cross_attn_layers argument
- Huber loss option (more robust than MSE)
- Gradient accumulation for larger effective batch size
- AMP (Automatic Mixed Precision) for ~2-3x speedup on GPU
- Optimized DataLoader with pin_memory, persistent workers, prefetch
- cudnn.benchmark for fastest convolution algorithms

Handles the custom batching needed for:
- Drug graphs (auto-batched by PyG: x, edge_index, edge_attr, batch)
- Drug hyperedge_index (needs manual offset per graph in batch)
- Protein graphs (prot_node_feats, prot_edge_index, prot_batch — all manual)
"""

import sys
import os

# Explicitly add the project root to sys.path for module discovery.
# Crucial when running as a module (-m src.train) or in subprocesses.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import argparse
import json
import logging
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler

# Use the modern autocast API if available, fall back to legacy
try:
    from torch.amp import autocast as _autocast
    def autocast(enabled=False):
        return _autocast('cuda', enabled=enabled)
except ImportError:
    from torch.cuda.amp import autocast

from torch_geometric.data import Data, Batch
# IMPORTANT: Use torch's DataLoader, NOT PyG's!
# PyG's DataLoader silently discards custom collate_fn.
from torch.utils.data import DataLoader, Sampler

from src.dataset import DTADataset
from src.model import DeepDTA
from src.splits import create_splits
from src.utils import set_seed, get_device, create_dirs
from src.metrics import DTAMetrics, EarlyStoppingCallback, MetricsTracker

import numpy as np
from tqdm import tqdm
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Length-bucketed sampler to reduce padding waste
# ---------------------------------------------------------------------------

class LengthBucketSampler(Sampler):
    """
    Groups samples by protein length so each batch has similar-length proteins.
    This dramatically reduces padding waste in cross-attention.

    Without this: a batch with proteins of length [50, 900] pads everything to 900.
    With this: batches group similar lengths, e.g., [45, 50, 52] or [880, 900, 910].
    """

    def __init__(self, dataset, prot_node_feats, batch_size, shuffle=True):
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.lengths = []
        for i in range(len(dataset)):
            prot_idx = dataset[i].prot_idx.item()
            prot_len = prot_node_feats[prot_idx].shape[0]
            self.lengths.append(prot_len)

        self.sorted_indices = np.argsort(self.lengths)

    def __iter__(self):
        batches = []
        for i in range(0, len(self.sorted_indices), self.batch_size):
            batch = self.sorted_indices[i:i + self.batch_size].tolist()
            batches.append(batch)

        if self.shuffle:
            np.random.shuffle(batches)

        for batch in batches:
            yield from batch

    def __len__(self):
        return len(self.sorted_indices)


# ---------------------------------------------------------------------------
# Custom collate function for batching drug + protein graphs
# ---------------------------------------------------------------------------

def make_dta_collate_fn(prot_node_feats, prot_edge_index):
    """
    Create a collate function that has access to protein data.

    Since protein data is stored separately (not per-pair), the collate
    function needs to look up protein features by prot_idx at batch time.
    """

    def dta_collate_fn(data_list):
        """
        Custom collate that:
        1. Lets PyG batch drug graph fields (x, edge_index, edge_attr, batch)
        2. Looks up protein data by prot_idx and manually batches it
        3. Re-indexes hyperedge_index for each drug graph in the batch
        """
        hyper_idx_list = []
        drug_num_atoms = []
        prot_indices = []

        clean_data_list = []
        for d in data_list:
            hyper_idx_list.append(d.hyperedge_index)
            drug_num_atoms.append(d.x.shape[0])
            prot_indices.append(d.prot_idx.item())

            clean = Data(
                x=d.x,
                edge_index=d.edge_index,
                edge_attr=d.edge_attr,
                y=d.y,
                drug_idx=d.drug_idx,
                prot_idx=d.prot_idx,
                num_atoms=d.num_atoms,
            )
            clean_data_list.append(clean)

        batch = Batch.from_data_list(clean_data_list)

        # --- Look up and batch protein graphs ---
        prot_feats_all = []
        prot_edges_all = []
        prot_batch_all = []
        prot_offset = 0

        for i, pidx in enumerate(prot_indices):
            feats = prot_node_feats[pidx]
            edges = prot_edge_index[pidx]
            num_res = feats.shape[0]
            prot_feats_all.append(feats)
            if edges.numel() > 0:
                prot_edges_all.append(edges + prot_offset)
            prot_batch_all.append(
                torch.full((num_res,), i, dtype=torch.long)
            )
            prot_offset += num_res

        batch.prot_node_feats = torch.cat(prot_feats_all, dim=0)
        if len(prot_edges_all) > 0:
            batch.prot_edge_index = torch.cat(prot_edges_all, dim=1)
        else:
            batch.prot_edge_index = torch.empty((2, 0), dtype=torch.long)
        batch.prot_batch = torch.cat(prot_batch_all, dim=0)

        # --- Manually re-index hyperedge_index ---
        hyper_all = []
        atom_offset = 0
        hyper_offset = 0

        for i, hyper_idx in enumerate(hyper_idx_list):
            num_atoms = drug_num_atoms[i]
            if hyper_idx.numel() > 0:
                node_ids  = hyper_idx[0] + atom_offset
                hedge_ids = hyper_idx[1] + hyper_offset
                hyper_all.append(torch.stack([node_ids, hedge_ids], dim=0))
                num_hedges = (
                    hyper_idx[1].max().item() + 1
                    if hyper_idx.shape[1] > 0 else 0
                )
                hyper_offset += num_hedges
            atom_offset += num_atoms

        if len(hyper_all) > 0:
            batch.hyperedge_index = torch.cat(hyper_all, dim=1)
        else:
            batch.hyperedge_index = torch.empty((2, 0), dtype=torch.long)

        return batch

    return dta_collate_fn


# ---------------------------------------------------------------------------
# Warmup + Cosine Annealing LR Scheduler
# ---------------------------------------------------------------------------

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine annealing."""

    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7,
                 last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            factor = (self.last_epoch + 1) / max(1, self.warmup_epochs)
            return [base_lr * factor for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * factor
                for base_lr in self.base_lrs
            ]


# ---------------------------------------------------------------------------
# Training & validation functions
# ---------------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, device,
                grad_accum_steps=1, max_grad_norm=1.0, scaler=None,
                use_amp=False):
    """Train for one epoch with gradient accumulation, clipping, AMP, and NaN detection."""
    model.train()
    total_loss = 0.0
    batch_count = 0
    nan_count = 0
    optimizer.zero_grad()

    progress_bar = tqdm(loader, desc="Training", leave=False)
    for step, data in enumerate(progress_bar):
        data = data.to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            output = model(data)
            y_true = data.y.view(-1)
            loss = criterion(output.view(-1), y_true) / grad_accum_steps

        if not torch.isfinite(loss):
            nan_count += 1
            logger.warning(f"NaN/Inf loss at step {step} — skipping batch "
                           f"(total NaN batches: {nan_count})")
            optimizer.zero_grad()
            if scaler is not None:
                scaler.update()
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            if scaler is not None:
                scaler.unscale_(optimizer)
                valid_grads = True
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        valid_grads = False
                        break
                if not valid_grads:
                    nan_count += 1
                    logger.warning(f"NaN/Inf gradients at step {step} — "
                                   "skipping optimizer step")
                    optimizer.zero_grad()
                    scaler.update()
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               max_norm=max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               max_norm=max_grad_norm)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        batch_count += 1
        progress_bar.set_postfix({'loss': f'{total_loss / batch_count:.4f}'})

    if nan_count > 0:
        logger.warning(f"Epoch had {nan_count} NaN/Inf batches out of "
                       f"{batch_count + nan_count} total")

    avg_loss = total_loss / max(batch_count, 1)
    return avg_loss, nan_count


def validate(model, loader, criterion, device, use_amp=False):
    """Validate model on dataset with optional AMP and NaN detection."""
    model.eval()
    total_loss = 0.0
    preds = []
    targets = []
    batch_count = 0
    nan_count = 0

    progress_bar = tqdm(loader, desc="Validation", leave=False)
    with torch.no_grad():
        for data in progress_bar:
            data = data.to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                output = model(data)
                y_true = data.y.view(-1)
                loss = criterion(output.view(-1), y_true)

            output_f32 = output.view(-1).float()
            if torch.isnan(output_f32).any() or torch.isinf(output_f32).any():
                nan_count += 1
                output_f32 = torch.nan_to_num(output_f32, nan=0.0,
                                               posinf=10.0, neginf=-10.0)

            total_loss += loss.item() if torch.isfinite(loss) else 0.0
            batch_count += 1
            preds.extend(output_f32.cpu().numpy())
            targets.extend(y_true.float().cpu().numpy())

    if nan_count > 0:
        logger.warning(f"Validation had {nan_count} batches with NaN/Inf "
                       f"predictions out of {batch_count} total")

    preds   = np.array(preds)
    targets = np.array(targets)

    metrics = DTAMetrics.calculate_all_metrics(targets, preds)
    metrics['loss'] = total_loss / max(batch_count, 1)

    return metrics


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Train HCAF-DTA v2 DeepDTA model'
    )

    # Data
    parser.add_argument('--dataset', type=str, default='davis',
                        help='Dataset name: davis or kiba')
    parser.add_argument('--split', type=str, default='warm',
                        help='Split type: warm, cold_drug, cold_protein')
    parser.add_argument('--batch_size', type=int, default=32)

    # Training
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--scheduler', type=str, default='warmup_cosine',
                        choices=['warmup_cosine', 'plateau', 'cosine'])
    parser.add_argument('--loss', type=str, default='mse',
                        choices=['mse', 'huber'],
                        help='Loss function (huber is more robust to outliers)')

    # Drug encoder
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_gnn_layers', type=int, default=3)
    parser.add_argument('--num_hypergraph_layers', type=int, default=2)
    parser.add_argument('--jk_mode', type=str, default='cat',
                        choices=['cat', 'max', 'lstm', 'none'])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--fusion_dim', type=int, default=512)

    # Protein encoder
    parser.add_argument('--esm_dim', type=int, default=1280)
    parser.add_argument('--num_prot_gat_layers', type=int, default=4)
    parser.add_argument('--num_prot_gat_heads', type=int, default=4)

    # Cross-attention
    parser.add_argument('--num_cross_attn_heads', type=int, default=4)
    parser.add_argument('--num_cross_attn_layers', type=int, default=2)
    parser.add_argument('--no_cross_attention', action='store_true')

    # Novel components (HGF + BAAB)
    parser.add_argument('--no_hgf', action='store_true',
                        help='Disable Hierarchical Gated Fusion')
    parser.add_argument('--no_baab', action='store_true',
                        help='Disable Binding-Aware Attention Bias')
    parser.add_argument('--num_baab_basis', type=int, default=4,
                        help='Number of BAAB basis vectors (K)')

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, or cpu (XLA/TPU disabled)')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode with small dataset')
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--no_bucket_sampling', action='store_true')
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable Automatic Mixed Precision')
    parser.add_argument('--fast_mode', action='store_true',
                        help='Enable cudnn.benchmark + disable deterministic '
                             'for ~10-20%% speed boost (slightly non-deterministic)')

    args = parser.parse_args()

    # ---------- Setup ----------
    set_seed(args.seed)
    device = get_device(args.device)
    create_dirs([args.save_dir])

    use_amp = (device.type == 'cuda' and not args.no_amp)
    scaler  = GradScaler() if use_amp else None

    if device.type == 'cuda':
        if args.fast_mode:
            torch.backends.cudnn.benchmark    = True
            torch.backends.cudnn.deterministic = False
            logger.info("Fast mode: cudnn.benchmark=True, deterministic=False")
        else:
            torch.backends.cudnn.benchmark = True
            logger.info("cudnn.benchmark=True (auto-tune conv algorithms)")

        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name}, VRAM: {gpu_mem:.1f} GB")
        logger.info(f"AMP (FP16 mixed precision): {'ON' if use_amp else 'OFF'}")

    logger.info(f"Configuration: {vars(args)}")
    logger.info(f"Device: {device}")

    # ---------- Load dataset ----------
    logger.info(f"Loading {args.dataset.upper()} dataset...")
    dataset = DTADataset(root='data', dataset_name=args.dataset)

    prot_node_feats_dict = dataset.prot_node_feats
    prot_edge_index_dict = dataset.prot_edge_index
    logger.info(f"Loaded {len(prot_node_feats_dict)} unique proteins")

    if args.debug:
        indices = list(range(min(500, len(dataset))))
        dataset = dataset[indices]
        logger.info(f"DEBUG MODE: Using {len(indices)} samples")

    logger.info(f"Dataset size: {len(dataset)}")

    sample = dataset[0]
    num_features_xd  = sample.x.shape[1]
    has_edge_attr    = hasattr(sample, 'edge_attr') and sample.edge_attr is not None
    num_edge_features = sample.edge_attr.shape[1] if has_edge_attr else 0
    first_prot_idx   = next(iter(prot_node_feats_dict))
    esm_dim          = prot_node_feats_dict[first_prot_idx].shape[1]
    sample_prot_idx  = sample.prot_idx.item()
    logger.info(f"Drug features: {num_features_xd} atom, {num_edge_features} edge")
    logger.info(f"Protein ESM dim: {esm_dim}")
    logger.info(f"Sample: {sample.x.shape[0]} atoms, "
                f"{prot_node_feats_dict[sample_prot_idx].shape[0]} residues, "
                f"y={sample.y.item():.4f}")

    # ---------- Split ----------
    logger.info(f"Creating {args.split} splits...")
    train_idx, val_idx, test_idx = create_splits(
        dataset, args.split, seed=args.seed
    )
    logger.info(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    collate_fn = make_dta_collate_fn(prot_node_feats_dict, prot_edge_index_dict)

    train_dataset = dataset[train_idx]
    val_dataset   = dataset[val_idx]
    test_dataset  = dataset[test_idx]

    if not args.no_bucket_sampling and not args.debug:
        logger.info("Using length-bucketed sampling for training")
        train_sampler = LengthBucketSampler(
            train_dataset, prot_node_feats_dict, args.batch_size, shuffle=True
        )
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, sampler=train_sampler,
            num_workers=args.num_workers, drop_last=False,
            collate_fn=collate_fn,
            pin_memory=(device.type == 'cuda'),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, drop_last=False,
            collate_fn=collate_fn,
            pin_memory=(device.type == 'cuda'),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    # ---------- Model ----------
    logger.info("Building model...")
    model = DeepDTA(
        num_features_xd=num_features_xd,
        hidden_dim=args.hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        num_hypergraph_layers=args.num_hypergraph_layers,
        num_edge_features=num_edge_features,
        use_edge_features=has_edge_attr,
        jk_mode=args.jk_mode if args.jk_mode != 'none' else None,
        esm_dim=esm_dim,
        num_prot_gat_layers=args.num_prot_gat_layers,
        num_prot_gat_heads=args.num_prot_gat_heads,
        num_cross_attn_heads=args.num_cross_attn_heads,
        num_cross_attn_layers=args.num_cross_attn_layers,
        use_cross_attention=not args.no_cross_attention,
        use_baab=not args.no_baab,
        num_baab_basis=args.num_baab_basis,
        use_hgf=not args.no_hgf,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
    ).to(device)

    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters:     {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # ---------- Optimizer ----------
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ---------- Loss ----------
    if args.loss == 'huber':
        criterion = nn.HuberLoss(delta=1.0)
        logger.info("Using Huber loss (robust to outliers)")
    else:
        criterion = nn.MSELoss()
        logger.info("Using MSE loss")

    # ---------- Scheduler ----------
    if args.scheduler == 'warmup_cosine':
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs,
        )
    elif args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-7,
        )
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---------- Callbacks ----------
    early_stopping  = EarlyStoppingCallback(patience=args.patience, metric='val_loss', mode='min')
    metrics_tracker = MetricsTracker()

    # ---------- Training loop ----------
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)

    best_val_mse        = float('inf')
    best_model_state    = None
    best_epoch          = 0
    epoch               = -1
    training_start_time = time.time()
    cumulative_nan_count = 0
    AMP_NAN_THRESHOLD    = 3

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, epoch_nan_count = train_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_accum_steps=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            scaler=scaler,
            use_amp=use_amp,
        )

        cumulative_nan_count += epoch_nan_count
        if use_amp and cumulative_nan_count >= AMP_NAN_THRESHOLD:
            logger.warning(
                f"!!! AUTO-DISABLING AMP after {cumulative_nan_count} total "
                "NaN batches — switching to full FP32 for stability !!!"
            )
            use_amp  = False
            scaler   = None
            cumulative_nan_count = 0

        val_metrics = validate(model, val_loader, criterion, device, use_amp=use_amp)

        if args.scheduler == 'plateau':
            scheduler.step(val_metrics['mse'])
        elif args.scheduler in ('warmup_cosine', 'cosine'):
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        metrics_tracker.update(
            train_loss=train_loss,
            val_loss=val_metrics['loss'],
            val_mse=val_metrics['mse'],
            val_rmse=val_metrics['rmse'],
            val_r2=val_metrics['r2'],
            val_ci=val_metrics['ci'],
            learning_rate=current_lr,
        )

        epoch_time = time.time() - epoch_start
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                f"Epoch {epoch+1:3d}/{args.epochs} | "
                f"LR: {current_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val MSE: {val_metrics['mse']:.4f} | "
                f"Val RMSE: {val_metrics['rmse']:.4f} | "
                f"Val R2: {val_metrics['r2']:.4f} | "
                f"Val CI: {val_metrics['ci']:.4f} | "
                f"Time: {epoch_time:.1f}s"
            )

        if val_metrics['mse'] < best_val_mse:
            best_val_mse     = val_metrics['mse']
            best_epoch       = epoch + 1
            best_model_state = {
                'epoch': epoch + 1,
                'model_state_dict': {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                },
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'args': vars(args),
            }
            checkpoint_path = os.path.join(
                args.save_dir, f'best_model_{args.dataset}_{args.split}.pth'
            )
            torch.save(best_model_state, checkpoint_path)
            logger.info(
                f"  -> New best model at epoch {epoch+1} "
                f"(MSE={val_metrics['mse']:.4f}, CI={val_metrics['ci']:.4f})"
            )

        if early_stopping(val_metrics['mse']):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

    # ---------- Test set evaluation ----------
    total_training_time = time.time() - training_start_time
    logger.info("\n" + "=" * 60)
    logger.info(f"Training completed in {total_training_time:.1f}s "
                f"({total_training_time/60:.1f} min)")
    logger.info("Evaluating best model on test set...")
    logger.info("=" * 60)

    if best_model_state is not None:
        model.load_state_dict(best_model_state['model_state_dict'])
        model = model.to(device)
        logger.info(f"Loaded best model from epoch {best_epoch}")

    test_metrics = validate(model, test_loader, criterion, device, use_amp=use_amp)
    logger.info(DTAMetrics.get_summary_string(test_metrics))

    # ---------- Save results ----------
    results = {
        'dataset': args.dataset,
        'split': args.split,
        'best_epoch': best_epoch,
        'total_epochs_run': epoch + 1,
        'training_time_seconds': round(total_training_time, 1),
        'training_time_minutes': round(total_training_time / 60, 1),
        'timestamp': datetime.now().isoformat(),
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'best_val_metrics': {
            k: float(v) for k, v in best_model_state['val_metrics'].items()
        } if best_model_state else {},
        'args': vars(args),
        'model_info': {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'num_features_xd': num_features_xd,
            'num_edge_features': num_edge_features,
            'esm_dim': esm_dim,
        },
        'performance': {
            'amp_enabled': use_amp,
            'amp_auto_disabled': (not use_amp and not args.no_amp and device.type == 'cuda'),
            'total_nan_batches': cumulative_nan_count,
            'cudnn_benchmark': (
                torch.backends.cudnn.benchmark if device.type == 'cuda' else False
            ),
            'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A',
        },
        'training_history': metrics_tracker.history,
    }

    results_path = os.path.join(
        args.save_dir, f'results_{args.dataset}_{args.split}.json'
    )
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")
    logger.info("Training complete!")
    return results


if __name__ == "__main__":
    main()
