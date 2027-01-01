from typing import Any

from src.filters.base import DatasetFilter
from src.filters.organic import OrganicFloor
from src.filters.perplexity import PerplexitySelection

FILTERS: dict[str, type[DatasetFilter]] = {
    f.name: f for f in (PerplexitySelection, OrganicFloor)
}


def build_filter(spec: dict[str, Any]) -> DatasetFilter:
    """The filter a config entry names, built from the entry's other keys."""
    params = {key: value for key, value in spec.items() if key != "name"}
    return FILTERS[spec["name"]](**params)
