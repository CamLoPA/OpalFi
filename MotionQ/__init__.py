"""M8 for precomputed Widar AP/DFS observations."""

from .config import load_config
from .model import M8Output, M8Widar
from .train import train

__all__ = ["M8Output", "M8Widar", "load_config", "train"]
