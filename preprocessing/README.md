# Preprocessing

Please follow the data preprocessing steps in [CBraMod](https://github.com/wjq-learning/CBraMod).

## Meta-feature extraction

After preprocessing an LMDB dataset, run the following from the repository root to generate the meta-features used by EmBrace:

```python
from preprocessing.extractor import generate_meta_features_from_prepocessed_db

data_path = "/path/to/processed_dataset"
generate_meta_features_from_prepocessed_db(data_path, f"{data_path}/meta_features")
```
