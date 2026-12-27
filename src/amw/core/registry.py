"""
amw.core.registry
=================
**Finds a product by its name: `"ltc"`, `"whole_life"` and the others.**

Inputs : products, each registered under its name.
Calc   : a lookup. A name that is not there is an error that lists those that are.
Outputs: `PRODUCT_REGISTRY`, the one list of products.

Upstream  : `amw.projection.products`, which registers each product.
Downstream: `ProjectionEngine`, which reads a policy's `product` column; `amw.runner.company`.
Back-trace: `docs/methods.md` (adding a product).
"""

from __future__ import annotations

from typing import Dict, Generic, Iterator, List, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A simple keyed registry with decorator and dict-style access."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, T] = {}

    def register(self, name: str, obj: T | None = None):
        """Register `obj` under `name`; usable directly or as a decorator."""
        if obj is not None:
            self._items[name] = obj
            return obj

        def _decorator(target: T) -> T:
            self._items[name] = target
            return target

        return _decorator

    def get(self, name: str) -> T:
        if name not in self._items:
            raise KeyError(
                f"{self.kind} '{name}' is not registered. "
                f"Known: {sorted(self._items)}"
            )
        return self._items[name]

    def names(self) -> List[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


PRODUCT_REGISTRY: "Registry" = Registry("product")
