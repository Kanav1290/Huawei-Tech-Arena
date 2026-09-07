import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from torch import nn


BACKBONE_MODULE = (
    "pointcept.models.point_transformer_v3."
    "point_transformer_v3m1_base"
)
STRUCTURE_MODULE = "pointcept.models.utils.structure"


class RecordingPointTransformerV3(nn.Module):
    last_init_kwargs = None

    def __init__(self, **kwargs):
        super().__init__()
        type(self).last_init_kwargs = kwargs


class FakePoint(dict):
    pass


def fake_package(name):
    module = types.ModuleType(name)
    module.__path__ = []
    return module


class Ptv3ModelConfigurationTests(unittest.TestCase):
    def test_uses_patch_schedule_from_latest_training_run(self):
        backbone_module = types.ModuleType(BACKBONE_MODULE)
        backbone_module.PointTransformerV3 = RecordingPointTransformerV3

        structure_module = types.ModuleType(STRUCTURE_MODULE)
        structure_module.Point = FakePoint

        fake_modules = {
            "pointcept": fake_package("pointcept"),
            "pointcept.models": fake_package("pointcept.models"),
            "pointcept.models.point_transformer_v3": fake_package(
                "pointcept.models.point_transformer_v3"
            ),
            BACKBONE_MODULE: backbone_module,
            "pointcept.models.utils": fake_package(
                "pointcept.models.utils"
            ),
            STRUCTURE_MODULE: structure_module,
        }

        model_path = (
            Path(__file__).resolve().parents[1]
            / "model_ptv3_finetune.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_ptv3_model_configuration_under_test",
            model_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)

        model_module = importlib.util.module_from_spec(spec)

        with patch.dict(sys.modules, fake_modules):
            sys.modules[spec.name] = model_module
            spec.loader.exec_module(model_module)
            model_module.build_ptv3(
                in_channels=4,
                drop_path=0.3,
            )

        kwargs = RecordingPointTransformerV3.last_init_kwargs
        self.assertIsNotNone(kwargs)

        self.assertEqual(
            kwargs["enc_patch_size"],
            (64, 128, 256, 512, 1024),
        )
        self.assertEqual(
            kwargs["dec_patch_size"],
            (64, 128, 256, 512),
        )
        self.assertEqual(kwargs["drop_path"], 0.3)


if __name__ == "__main__":
    unittest.main()