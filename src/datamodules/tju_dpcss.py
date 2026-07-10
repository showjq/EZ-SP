import logging

from src.datamodules.base import BaseDataModule
from src.datasets import MiniTJUDPCSS, TJUDPCSS


log = logging.getLogger(__name__)


class TJUDPCSSDataModule(BaseDataModule):
    """LightningDataModule for the TJU-DPCSS street-scene LiDAR dataset."""

    _DATASET_CLASS = TJUDPCSS
    _MINIDATASET_CLASS = MiniTJUDPCSS


if __name__ == "__main__":
    import hydra
    import omegaconf
    import pyrootutils

    root = str(pyrootutils.setup_root(__file__, pythonpath=True))
    cfg = omegaconf.OmegaConf.load(root + "/configs/datamodule/semantic/tju_dpcss.yaml")
    cfg.data_dir = root + "/../.."
    _ = hydra.utils.instantiate(cfg)
