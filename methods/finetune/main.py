# methods/finetune/main.py

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from runtime.configuration import CLI_CONFIG_NAME, configuration_context
from runtime.compilation import configure_native_jit


@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "config"),
    config_name=CLI_CONFIG_NAME, version_base="1.1",
)
def main(config: DictConfig):
    if not config or OmegaConf.is_missing(config, "model") or OmegaConf.is_missing(config, "data"):
        raise ValueError("Select a fine tuning config: --config-name finetune/cbramod/bciciv2a")

    settings = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    configure_native_jit()
    from .runner import FinetuneRunner

    with configuration_context(settings, {}):
        return FinetuneRunner(settings).run()


if __name__ == "__main__":
    main()
