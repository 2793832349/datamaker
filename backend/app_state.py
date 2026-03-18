from __future__ import annotations

from dataclasses import dataclass

from .services.deepseek import DeepSeekSettings
from .services.jobs import JobStore


@dataclass
class AppState:
    settings: DeepSeekSettings
    jobs: JobStore
