# data/datasets/isruc/s3.py

from data.datasets.isruc.common import prepare_isruc_datasets


def prepare_datasets_isruc_s3(data_dir, scale=None):
    return prepare_isruc_datasets(
        data_dir=data_dir, group=3, subject_count=10,
        train_subject_count=8, validation_subject_count=1, scale=scale,
    )
