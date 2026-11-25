# methods/embrace/main.py

from pathlib import Path

import hydra
from omegaconf import OmegaConf

from runtime.compilation import configure_native_jit
from runtime.configuration import CLI_CONFIG_NAME, configuration_context


@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "config"),
    config_name=CLI_CONFIG_NAME, version_base="1.1",
)
def main(config):
    settings = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    configure_native_jit()
    from .runner import EmBraceRunner

    with configuration_context(settings, {}):
        return EmBraceRunner(settings).run()


if __name__ == "__main__":
    main()
