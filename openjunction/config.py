"""Experiment grid from the OpenJunction methodology.

Four model settings x three training-data budgets x three seeds = 36 runs.
"""
from dataclasses import dataclass, asdict
from itertools import product

MODELS = ("cnn", "cnn_aug", "mnv2_frozen", "mnv2_finetune")
FRACTIONS = (0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)


@dataclass
class RunConfig:
    model: str
    fraction: float
    seed: int
    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3            # custom CNN and frozen-backbone head
    finetune_lr: float = 1e-4   # partially unfrozen MobileNetV2
    weight_decay: float = 1e-4
    patience: int = 5           # early stopping on validation macro F1
    image_size: int = 224
    frames_per_clip: int = 5

    @property
    def augment(self) -> bool:
        return self.model != "cnn"

    @property
    def name(self) -> str:
        return f"{self.model}_f{int(self.fraction * 100)}_s{self.seed}"

    def to_dict(self):
        return asdict(self) | {"name": self.name, "augment": self.augment}


def experiment_grid():
    return [RunConfig(m, f, s) for m, f, s in product(MODELS, FRACTIONS, SEEDS)]
