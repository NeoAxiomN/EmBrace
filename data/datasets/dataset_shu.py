# data/datasets/dataset_shu.py

from data.storage.lmdb import prepare_lmdb_datasets


def prepare_datasets_shu(data_dir, scale=None):
    return prepare_lmdb_datasets(data_dir=data_dir, scale=scale)
