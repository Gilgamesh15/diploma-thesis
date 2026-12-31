from src.data.base import DatasetAdapter
from src.data.code_search_net import CodeSearchNet
from src.data.dolly import Dolly

DATASETS: dict[str, type[DatasetAdapter]] = {a.name: a for a in (Dolly, CodeSearchNet)}
