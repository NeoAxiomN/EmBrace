# data/datasets/isruc/__init__.py

from data.datasets.isruc.s1 import prepare_datasets_isruc_s1
from data.datasets.isruc.s3 import prepare_datasets_isruc_s3

__all__ = ["prepare_datasets_isruc_s1", "prepare_datasets_isruc_s3"]
