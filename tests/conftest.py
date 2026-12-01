"""Fixtures compartidas."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.config import SEMILLA


@pytest.fixture(autouse=True)
def fijar_semillas() -> None:
    """Fija las semillas para que los tests sean deterministas."""
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
