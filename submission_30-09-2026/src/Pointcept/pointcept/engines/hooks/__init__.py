"""
Minimal stand-in for Pointcept's `pointcept.engines.hooks` so that
`pointcept.models.modules` can import `HookBase` in this inference-only
package. Pointcept's full engines package (trainer, hooks, loggers) is not
shipped because it depends on wandb, tensorboardX, cv2 and other packages
that are not needed to run the landmark extractor.
"""
from .default import HookBase

__all__ = ["HookBase"]
