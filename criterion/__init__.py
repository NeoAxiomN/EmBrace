# criterion/__init__.py

from criterion.registry import create_objective
from criterion.supervised import LossOutput, SupervisedObjective

__all__ = ["LossOutput", "SupervisedObjective", "create_objective"]
