# data/datasets/isruc/s1.py

from data.datasets.isruc.common import prepare_isruc_datasets


def prepare_datasets_isruc_s1(data_dir, scale=None):
    return prepare_isruc_datasets(
        data_dir=data_dir, group=1, subject_count=100,
        train_subject_count=80, validation_subject_count=10, scale=scale,
    )
