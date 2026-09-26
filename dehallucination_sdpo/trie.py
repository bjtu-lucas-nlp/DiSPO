"""Token trie defining catalog-valid next-token support."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PrefixState:
    prefix_ids: Tuple[int, ...]
    allowed_token_ids: Tuple[int, ...]
    position: int
    is_exit_predecessor: bool


@dataclass(frozen=True)
class Trace:
    token_ids: Tuple[int, ...]
    states: Tuple[PrefixState, ...]
    exited: bool
    exit_position: Optional[int]
    completed_item: bool


class CatalogTrie:
    def __init__(self) -> None:
        self.children: List[Dict[int, int]] = [{}]
        self.terminal: List[bool] = [False]
        self.num_paths = 0

    @property
    def num_nodes(self) -> int:
        return len(self.children)

    def insert(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        node = 0
        for raw_token in token_ids:
            token = int(raw_token)
            if token not in self.children[node]:
                self.children[node][token] = len(self.children)
                self.children.append({})
                self.terminal.append(False)
            node = self.children[node][token]
        if not self.terminal[node]:
            self.terminal[node] = True
            self.num_paths += 1

    def node(self, prefix_ids: Sequence[int]) -> Optional[int]:
        node = 0
        for raw_token in prefix_ids:
            nxt = self.children[node].get(int(raw_token))
            if nxt is None:
                return None
            node = nxt
        return node

    def allowed_from_node(self, node: int, eos_token_id: Optional[int]) -> Tuple[int, ...]:
        allowed = list(self.children[node])
        if self.terminal[node] and eos_token_id is not None:
            allowed.append(int(eos_token_id))
        return tuple(sorted(set(allowed)))

    def allowed_next(self, prefix_ids: Sequence[int], eos_token_id: Optional[int]) -> Tuple[int, ...]:
        node = self.node(prefix_ids)
        return () if node is None else self.allowed_from_node(node, eos_token_id)

    def trace(self, token_ids: Sequence[int], eos_token_id: Optional[int]) -> Trace:
        ids = tuple(int(x) for x in token_ids)
        states: List[PrefixState] = []
        prefix: List[int] = []
        node = 0
        exited = False
        exit_position: Optional[int] = None
        completed = False
        for position, token in enumerate(ids):
            allowed = self.allowed_from_node(node, eos_token_id)
            is_allowed = token in allowed
            states.append(
                PrefixState(tuple(prefix), allowed, position, not is_allowed)
            )
            if not is_allowed:
                exited = True
                exit_position = position
                break
            if eos_token_id is not None and token == int(eos_token_id):
                completed = self.terminal[node]
                break
            prefix.append(token)
            node = self.children[node][token]
        else:
            completed = self.terminal[node]
        return Trace(ids, tuple(states), exited, exit_position, completed)

    def summary(self) -> str:
        return f"CatalogTrie(paths={self.num_paths}, nodes={self.num_nodes})"


def build_catalog_trie(
    catalog: Iterable[str],
    tokenizer,
    include_leading_space_variant: bool = True,
) -> CatalogTrie:
    trie = CatalogTrie()
    for raw_item in sorted({str(x).strip() for x in catalog if str(x).strip()}):
        variants = [raw_item]
        if include_leading_space_variant:
            variants.append(" " + raw_item)
        for text in variants:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if ids:
                trie.insert(ids)
    return trie


def select_states(
    trace: Trace,
    mode: str,
    max_prefixes: int,
    ooc_only: bool,
) -> List[PrefixState]:
    if ooc_only and not trace.exited:
        return []
    states = list(trace.states)
    if not states:
        return []
    if mode == "first_exit":
        return [states[-1]] if trace.exited else ([] if ooc_only else [states[-1]])
    if mode != "all_alive":
        raise ValueError(f"Unknown prefix mode: {mode}")
    if max_prefixes <= 0 or len(states) <= max_prefixes:
        return states
    if max_prefixes == 1:
        return [states[-1] if trace.exited else states[0]]
    indices = sorted(
        {round(i * (len(states) - 1) / (max_prefixes - 1)) for i in range(max_prefixes)}
    )
    if trace.exited and len(states) - 1 not in indices:
        indices[-1] = len(states) - 1
    return [states[index] for index in sorted(set(indices))]

