# data/datasets/dataset_bciciv2a.py

from data.storage.lmdb import prepare_lmdb_datasets


def prepare_datasets_bciciv2a(data_dir, scale=None):
    return prepare_lmdb_datasets(data_dir=data_dir, scale=scale)
