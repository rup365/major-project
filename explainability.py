"""
Explainability Module for Drug-Target Binding Affinity Prediction.

Provides tools for interpreting model predictions using:
1. Integrated Gradients for per-atom attribution analysis
2. Saliency maps for quick feature importance
3. Molecular visualization with RDKit
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from captum.attr import IntegratedGradients, Saliency
from rdkit import Chem
from rdkit.Chem import Draw, AllChem


class DrugTargetExplainer:
    """Wraps a trained DeepDTA model with attribution methods."""

    def __init__(self, model, device='cpu'):
        """
        Args:
            model:  Trained DeepDTA model
            device: Device to run computations on
        """
        self.model  = model
        self.device = device
        self.model.eval()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def explain_prediction(self, data, method='integrated_gradients'):
        """
        Explain a single drug-protein prediction.

        Args:
            data:   PyG Data object containing drug-protein pair
            method: 'integrated_gradients' or 'saliency'

        Returns:
            dict with keys 'atom_attributions' and 'prediction'
        """
        data = data.to(self.device)

        if method == 'integrated_gradients':
            return self._integrated_gradients_explain(data)
        elif method == 'saliency':
            return self._saliency_explain(data)
        else:
            raise ValueError(f"Unknown method: {method!r}. "
                             "Choose 'integrated_gradients' or 'saliency'.")

    def visualize_molecule_attribution(self, smiles, atom_attributions,
                                       save_path=None):
        """
        Visualize per-atom attributions on the 2-D molecule drawing.

        Colors range from blue (low attribution) to red (high attribution).

        Args:
            smiles:            SMILES string for the drug
            atom_attributions: 1-D array of attribution scores, one per atom
            save_path:         Optional path to save a PNG/SVG

        Returns:
            rdkit MolDraw2DCairo drawer object
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        norm_attr = (
            (atom_attributions - atom_attributions.min())
            / (atom_attributions.max() - atom_attributions.min() + 1e-8)
        )

        colors = {i: (1.0, 1.0 - a, 1.0 - a) for i, a in enumerate(norm_attr)}

        drawer = Draw.rdMolDraw2D.MolDraw2DCairo(800, 600)
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(range(mol.GetNumAtoms())),
            highlightAtomColors=colors,
        )
        drawer.FinishDrawing()

        if save_path:
            drawer.WriteDrawingText(save_path)

        return drawer

    def plot_top_features(self, atom_attributions, smiles, top_k=10,
                          save_path=None):
        """
        Bar chart of the top-k most important atoms.

        Args:
            atom_attributions: 1-D attribution array
            smiles:            SMILES string
            top_k:             Number of atoms to display
            save_path:         Optional path to save the figure
        """
        mol = Chem.MolFromSmiles(smiles)

        top_indices  = np.argsort(atom_attributions)[-top_k:][::-1]
        atom_symbols = [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in top_indices]
        top_scores   = atom_attributions[top_indices]

        plt.figure(figsize=(10, 6))
        plt.barh(range(top_k), top_scores, color='steelblue')
        plt.yticks(
            range(top_k),
            [f"{sym} (idx {idx})" for sym, idx in zip(atom_symbols, top_indices)]
        )
        plt.xlabel('Attribution Score')
        plt.title(f'Top {top_k} Most Important Atoms')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def protein_attention_analysis(self, data):
        """
        Placeholder for protein-residue attention analysis.

        Requires ProteinEncoder.forward() to be modified so it returns
        attention weights (outputs.attentions from the GATv2 layers).

        Returns:
            dict with an explanatory message
        """
        print("Protein attention analysis requires model modification to return "
              "attention weights.")
        print("Modify ProteinEncoder.forward() to return GATv2 attention outputs.")
        return {
            'message': 'Not implemented — requires attention weight extraction',
            'suggestion': 'Modify ProteinEncoder forward pass to return attention outputs',
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _integrated_gradients_explain(self, data):
        baseline = torch.zeros_like(data.x).to(self.device)

        def forward_func(node_features):
            data_copy   = data.clone()
            data_copy.x = node_features
            return self.model(data_copy)

        ig = IntegratedGradients(forward_func)
        data.x.requires_grad = True
        attributions = ig.attribute(data.x, baseline, target=0)

        return {
            'atom_attributions': attributions.abs().sum(dim=1).detach().cpu().numpy(),
            'prediction':        self.model(data).item(),
        }

    def _saliency_explain(self, data):
        def forward_func(node_features):
            data_copy   = data.clone()
            data_copy.x = node_features
            return self.model(data_copy)

        saliency = Saliency(forward_func)
        data.x.requires_grad = True
        attributions = saliency.attribute(data.x, target=0)

        return {
            'atom_attributions': attributions.abs().sum(dim=1).detach().cpu().numpy(),
            'prediction':        self.model(data).item(),
        }


# ---------------------------------------------------------------------------
# Dataset-level analysis helper
# ---------------------------------------------------------------------------

def analyze_dataset_predictions(model, dataset, num_samples=10, device='cpu'):
    """
    Analyse predictions (with saliency attributions) across multiple samples.

    Args:
        model:       Trained DeepDTA model
        dataset:     DTADataset (or subset)
        num_samples: Number of samples to analyse
        device:      Torch device string or object

    Returns:
        pd.DataFrame summarising predictions and atom attributions
    """
    explainer = DrugTargetExplainer(model, device)

    results = []
    for i in range(min(num_samples, len(dataset))):
        data = dataset[i]

        with torch.no_grad():
            pred = model(data.to(device)).item()

        explanation = explainer.explain_prediction(data, method='saliency')

        results.append({
            'sample_idx':            i,
            'prediction':            pred,
            'ground_truth':          data.y.item(),
            'error':                 abs(pred - data.y.item()),
            'mean_atom_attribution': explanation['atom_attributions'].mean(),
            'max_atom_attribution':  explanation['atom_attributions'].max(),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Demo entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.model import DeepDTA
    from src.dataset import DTADataset

    model_path = 'checkpoints_debug/best_model_davis_warm.pth'
    if not os.path.exists(model_path):
        print("\n⚠️  No trained model found at checkpoints_debug/best_model_davis_warm.pth")
        print("   Please run training first: python -m src.train --debug --epochs 2")
        raise SystemExit(1)

    print("\n🔬 Loading Drug-Target Explainer Demo...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")

    print("   Loading Model...", end=" ")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    ckpt_args  = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}

    if not os.path.exists('data/processed/davis_data.pt'):
        print("\n  Processed data not found. Run src/dataset.py first.")
        raise SystemExit(1)

    dataset           = DTADataset(root='data', dataset_name='davis')
    sample            = dataset[0]
    num_features_xd   = sample.x.shape[1]
    has_edge_attr     = hasattr(sample, 'edge_attr') and sample.edge_attr is not None
    num_edge_features = sample.edge_attr.shape[1] if has_edge_attr else 0
    first_prot_idx    = next(iter(dataset.prot_node_feats))
    esm_dim           = dataset.prot_node_feats[first_prot_idx].shape[1]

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
    )

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    print("Done.")

    print("   Loading First Sample...", end=" ")
    try:
        data = dataset[0]
        print("Done.")

        print("\n🧠 Running Explainer (Saliency Map)...")
        explainer   = DrugTargetExplainer(model, device=device)
        explanation = explainer.explain_prediction(data, method='saliency')

        print("\n✅ Explanation Complete!")
        print(f"   Predicted Affinity:        {explanation['prediction']:.4f}")
        print(f"   True Affinity:             {data.y.item():.4f}")
        print(f"   Top Atom Importance Score: {explanation['atom_attributions'].max():.4f}")
        print("\n✨ Ready to visualize! (See notebook/explainability.ipynb for plots)")

    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
