import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from ptv3_finetune_pipeline import inference


class RecordingShuffleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.shuffle_orders = True


class RecordingBackbone(RecordingShuffleModule):
    def __init__(self):
        super().__init__()
        self.pool = RecordingShuffleModule()


class RecordingPtv3Model(nn.Module):
    last_init_kwargs = None

    def __init__(self, **kwargs):
        super().__init__()
        type(self).last_init_kwargs = kwargs
        self.backbone = RecordingBackbone()


class Ptv3CheckpointConfigurationTests(unittest.TestCase):
    def test_reconstructs_model_from_checkpoint_arguments(self):
        checkpoint = {
            "args": {
                "backbone": "ptv3_finetune",
                "n_sample": 8192,
                "ptv3_grid_size": 0.01,
                "ptv3_drop_path": 0.3,
            },
            "model_state": {},
            "epoch": 74,
            "val_med": 1.2943319208481732,
        }
        fake_model_module = SimpleNamespace(
            PinnaLandmarkNetPTv3Finetune=RecordingPtv3Model
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory) / "ptv3_best_model.pt"
            )
            checkpoint_path.touch()

            with (
                patch.object(
                    inference.torch,
                    "load",
                    return_value=checkpoint,
                ),
                patch.object(
                    inference.importlib,
                    "import_module",
                    return_value=fake_model_module,
                ),
            ):
                bundle = inference.load_ptv3_inference_bundle(
                    checkpoint_path=checkpoint_path,
                    device="cpu",
                )

        self.assertEqual(
            RecordingPtv3Model.last_init_kwargs,
            {
                "in_channels": 4,
                "heatmap_temp": 10.0,
                "grid_size": 0.01,
                "drop_path": 0.3,
            },
        )
        self.assertEqual(bundle.n_sample, 8192)
        self.assertEqual(bundle.epoch, 74)
        self.assertAlmostEqual(
            bundle.val_med_mm,
            1.2943319208481732,
        )

        shuffle_flags = [
            module.shuffle_orders
            for module in bundle.model.modules()
            if hasattr(module, "shuffle_orders")
        ]

        self.assertTrue(shuffle_flags)
        self.assertTrue(
            all(flag is False for flag in shuffle_flags),
            f"all PTv3 inference shuffle flags must be disabled, got {shuffle_flags}",
        )


if __name__ == "__main__":
    unittest.main()