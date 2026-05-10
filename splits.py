import numpy as np
from sklearn.model_selection import KFold


def _get_internal_data(dataset):
    """Safely access internal data storage to avoid PyG deprecation warning.

    PyG warns when using `dataset.data` on a sliced InMemoryDataset.
    Using `dataset._data` avoids the warning while accessing the full data.
    """
    if hasattr(dataset, '_data') and dataset._data is not None:
        return dataset._data
    return dataset.data


def create_splits(dataset, split_type='warm', n_folds=5, seed=42):
    """
    Creates train/val/test splits.

    Args:
        dataset:    DTADataset
        split_type: 'warm', 'cold_drug', or 'cold_protein'
        n_folds:    number of folds (reserved for future cross-val use)
        seed:       random seed

    Returns:
        train_indices, val_indices, test_indices  (all np.ndarray)
    """
    np.random.seed(seed)

    internal_data = _get_internal_data(dataset)
    num_drugs = internal_data.drug_idx.max().item() + 1
    num_prots = internal_data.prot_idx.max().item() + 1

    n = len(dataset)
    indices = np.arange(n)

    if split_type == 'warm':
        # Random 80 / 10 / 10 split
        np.random.shuffle(indices)
        train_size = int(0.8 * n)
        val_size = int(0.1 * n)

        train_indices = indices[:train_size]
        val_indices   = indices[train_size:train_size + val_size]
        test_indices  = indices[train_size + val_size:]

    elif split_type == 'cold_drug':
        # Test set contains entirely unseen drugs
        drug_indices = np.arange(num_drugs)
        np.random.shuffle(drug_indices)

        train_drugs = set(drug_indices[:int(0.8 * num_drugs)])
        val_drugs   = set(drug_indices[int(0.8 * num_drugs):int(0.9 * num_drugs)])
        test_drugs  = set(drug_indices[int(0.9 * num_drugs):])

        train_indices, val_indices, test_indices = [], [], []
        for i in range(n):
            did = dataset[i].drug_idx.item()
            if did in train_drugs:
                train_indices.append(i)
            elif did in val_drugs:
                val_indices.append(i)
            elif did in test_drugs:
                test_indices.append(i)

        train_indices = np.array(train_indices)
        val_indices   = np.array(val_indices)
        test_indices  = np.array(test_indices)

    elif split_type == 'cold_protein':
        # Test set contains entirely unseen proteins
        prot_indices = np.arange(num_prots)
        np.random.shuffle(prot_indices)

        train_prots = set(prot_indices[:int(0.8 * num_prots)])
        val_prots   = set(prot_indices[int(0.8 * num_prots):int(0.9 * num_prots)])
        test_prots  = set(prot_indices[int(0.9 * num_prots):])

        train_indices, val_indices, test_indices = [], [], []
        for i in range(n):
            pid = dataset[i].prot_idx.item()
            if pid in train_prots:
                train_indices.append(i)
            elif pid in val_prots:
                val_indices.append(i)
            elif pid in test_prots:
                test_indices.append(i)

        train_indices = np.array(train_indices)
        val_indices   = np.array(val_indices)
        test_indices  = np.array(test_indices)

    else:
        raise ValueError(f"Unknown split type: {split_type!r}. "
                         "Choose from 'warm', 'cold_drug', 'cold_protein'.")

    return train_indices, val_indices, test_indices
