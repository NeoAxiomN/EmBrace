# data/datasets/dataset_faced.py

from data.storage.lmdb import prepare_lmdb_datasets


def prepare_datasets_faced(data_dir, scale=None):
    return prepare_lmdb_datasets(data_dir=data_dir, scale=scale)
