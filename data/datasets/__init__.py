# data/datasets/__init__.py

from importlib import import_module

from data.splits.sampling import stratified_partition_indices, stratified_support_indices

__all__ = ["create_datasets", "stratified_partition_indices", "stratified_support_indices"]

_DATASET_LOADERS = {
    "attention": (".dataset_attention", "prepare_datasets_attention"),
    "bciciv2a": (".dataset_bciciv2a", "prepare_datasets_bciciv2a"),
    "chb-mit": (".dataset_chb", "prepare_datasets_chb"),
    "faced": (".dataset_faced", "prepare_datasets_faced"),
    "hmc": (".dataset_hmc", "prepare_datasets_hmc"),
    "isruc-s1": (".isruc.s1", "prepare_datasets_isruc_s1"),
    "isruc-s3": (".isruc.s3", "prepare_datasets_isruc_s3"),
    "mumtaz": (".dataset_mumtaz", "prepare_datasets_mumtaz"),
    "physio": (".dataset_physio", "prepare_datasets_physio"),
    "seedv": (".dataset_seedv", "prepare_datasets_seedv"),
    "shu": (".dataset_shu", "prepare_datasets_shu"),
    "speech": (".dataset_speech", "prepare_datasets_speech"),
    "stress": (".dataset_stress", "prepare_datasets_stress"),
    "tuev": (".dataset_tuev", "prepare_datasets_tuev"),
}


def _get_dataset_loader(dataset_name):
    if dataset_name not in _DATASET_LOADERS:
        raise NotImplementedError(f"Dataset '{dataset_name}' is not implemented.")

    module_name, function_name = _DATASET_LOADERS[dataset_name]
    module = import_module(module_name, package=__name__)

    return getattr(module, function_name)


def create_datasets(dataset, data_dir, scale=None):
    dataset_loader = _get_dataset_loader(dataset)
    return dataset_loader(data_dir=data_dir, scale=scale)
