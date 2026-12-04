from src.data.base import DatasetAdapter
from src.data.code_search_net import CodeSearchNet
from src.data.oasst1 import Oasst1

DATASETS: dict[str, type[DatasetAdapter]] = {a.name: a for a in (Oasst1, CodeSearchNet)}
