"""
Evaluation script for trained HCAF-DTA v2 models.
Supports standard test-set evaluation and cold-start scenarios.

Updated for v2 data format:
- Uses separate protein data (prot_node_feats, prot_edge_index)
- Custom collate function from train.py
- torch.utils.data.DataLoader (NOT PyG's DataLoader)
"""

import os
import argparse
import torch
import torch.nn as nn
import json
import logging
from torch.utils.data import DataLoader

from src.dataset import DTADataset
from src.model import DeepDTA
from src.splits import create_splits
from src.utils import set_seed, get_device
from src.metrics import DTAMetrics
from src.train import make_dta_collate_fn

import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model, loader, device):
    """Evaluate model on a dataset."""
    model.eval()
    preds   = []
    targets = []

    progress_bar = tqdm(loader, desc="Evaluating")
    with torch.no_grad():
        for data in progress_bar:
            data   = data.to(device)
            output = model(data)

            if output is not None:
                preds.extend(output.view(-1).cpu().numpy())
                targets.extend(data.y.view(-1).cpu().numpy())

    return np.array(targets), np.array(preds)


def compute_metrics(targets, preds):
    """Compute comprehensive evaluation metrics."""
    return DTAMetrics.calculate_all_metrics(targets, preds)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate trained HCAF-DTA v2 models'
    )
    parser.add_argument('--dataset',    type=str, default='davis',
                        help='Dataset: davis or kiba')
    parser.add_argument('--split',      type=str, default='warm')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--device',     type=str, default='auto',
                        help='Device: auto, cuda, or cpu (XLA/TPU disabled)')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to saved model checkpoint')
    parser.add_argument('--debug',      action='store_true')

    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)

    # ---------- Load dataset ----------
    logger.info(f"Loading dataset: {args.dataset}")
    dataset = DTADataset(root='data', dataset_name=args.dataset)

    prot_node_feats_dict = dataset.prot_node_feats
    prot_edge_index_dict = dataset.prot_edge_index
    logger.info(f"Loaded {len(prot_node_feats_dict)} unique proteins")

    if args.debug:
        dataset = dataset[:100]

    sample            = dataset[0]
    num_features_xd   = sample.x.shape[1]
    has_edge_attr     = hasattr(sample, 'edge_attr') and sample.edge_attr is not None
    num_edge_features = sample.edge_attr.shape[1] if has_edge_attr else 0
    first_prot_idx    = next(iter(prot_node_feats_dict))
    esm_dim           = prot_node_feats_dict[first_prot_idx].shape[1]
    logger.info(f"Drug features: {num_features_xd} atom, {num_edge_features} edge")
    logger.info(f"Protein ESM dim: {esm_dim}")

    # ---------- Split ----------
    _, _, test_idx = create_splits(dataset, args.split, seed=args.seed)

    collate_fn = make_dta_collate_fn(prot_node_feats_dict, prot_edge_index_dict)

    # ---------- Load checkpoint ----------
    logger.info(f"Loading model from: {args.model_path}")
    if not os.path.isfile(args.model_path):
        logger.error(f"Model file not found: {args.model_path}")
        return

    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    ckpt_args  = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}

    # ---------- Build model ----------
    model = DeepDTA(
        num_features_xd=num_features_xd,
        hidden_dim=ckpt_args.get('hidden_dim', 128),
        num_gnn_layers=ckpt_args.get('num_gnn_layers', 3),
        num_hypergraph_layers=ckpt_args.get('num_hypergraph_layers', 2),
        num_edge_features=num_edge_features,
        use_edge_features=has_edge_attr,
        jk_mode=ckpt_args.get('jk_mode', 'cat'),
        esm_dim=esm_dim,
        num_prot_gat_layers=ckpt_args.get('num_prot_gat_layers', 4),
        num_prot_gat_heads=ckpt_args.get('num_prot_gat_heads', 4),
        num_cross_attn_heads=ckpt_args.get('num_cross_attn_heads', 4),
        num_cross_attn_layers=ckpt_args.get('num_cross_attn_layers', 2),
        use_cross_attention=not ckpt_args.get('no_cross_attention', False),
        use_baab=not ckpt_args.get('no_baab', False),
        num_baab_basis=ckpt_args.get('num_baab_basis', 4),
        use_hgf=not ckpt_args.get('no_hgf', False),
        fusion_dim=ckpt_args.get('fusion_dim', 512),
        dropout=ckpt_args.get('dropout', 0.2),
    ).to(device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    logger.info("Model loaded successfully")

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters:     {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # ---------- Evaluate ----------
    logger.info("Evaluating on test set...")
    test_dataset = dataset[test_idx]
    test_loader  = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn,
    )
    targets, preds = evaluate_model(model, test_loader, device)
    test_metrics   = compute_metrics(targets, preds)
    logger.info(DTAMetrics.get_summary_string(test_metrics))

    # ---------- SOTA comparison ----------
    print("\n" + "=" * 60)
    print("COMPARISON WITH SOTA (Davis warm split)")
    print("=" * 60)
    print(f"{'Method':<25} {'MSE':>8} {'CI':>8}")
    print("-" * 45)
    print(f"{'DeepDTA':<25} {'0.261':>8} {'0.878':>8}")
    print(f"{'GraphDTA (GIN)':<25} {'0.229':>8} {'0.893':>8}")
    print(f"{'DGraphDTA':<25} {'0.202':>8} {'0.904':>8}")
    print(f"{'HCAF-DTA (best SOTA)':<25} {'0.198':>8} {'0.908':>8}")
    print(f"{'Our Model (v2)':<25} {test_metrics['mse']:>8.4f} {test_metrics['ci']:>8.4f}")

    # ---------- Save results ----------
    results = {
        'dataset': args.dataset,
        'split': args.split,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'model_info': {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'esm_dim': esm_dim,
        },
    }
    results_file = args.model_path.replace('.pth', '_eval_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
