# data/datasets/dataset_mumtaz.py

from data.storage.lmdb import prepare_lmdb_datasets


def prepare_datasets_mumtaz(data_dir, scale=None):
    return prepare_lmdb_datasets(data_dir=data_dir, scale=scale)
