"""Registro de modelos disponibles (nombre -> clase)."""

from typing import Any

from .base import Recommender
from .baselines import MostPopular, RandomRec
from .factorization import IALS
from .graph import LightGCN, P3alpha, RP3beta
from .lightgcn_torch import LightGCNTorch  # PyTorch se importa solo al entrenar (opcional)
from .linear import EASE
from .neighborhood import ItemKNN, UserNeighborhood, original_repo_algorithm

REGISTRY = {
    "random": RandomRec,
    "mostpop": MostPopular,
    "user_neighborhood": UserNeighborhood,
    "itemknn": ItemKNN,
    "p3alpha": P3alpha,
    "rp3beta": RP3beta,
    "ease": EASE,
    "ials": IALS,
    "lightgcn": LightGCN,
    "lightgcn_torch": LightGCNTorch,
}


def build(name: str, **params: Any) -> Recommender:
    return REGISTRY[name](**params)


__all__ = [
    "EASE",
    "IALS",
    "REGISTRY",
    "ItemKNN",
    "LightGCN",
    "LightGCNTorch",
    "MostPopular",
    "P3alpha",
    "RP3beta",
    "RandomRec",
    "UserNeighborhood",
    "build",
    "original_repo_algorithm",
]
