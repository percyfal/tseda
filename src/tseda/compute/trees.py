"""Helpers for drawing local trees: which trees to show, and node styles.

Plain functions on `tskit` objects and dictionaries. They do no drawing
and keep no state.
"""

from collections.abc import Iterable, Mapping

import numpy as np
import tskit

TRACKED_STYLE = "stroke: black; stroke-width: 2px;"
"""Outline of the tracked (selected) sample nodes."""

HIGHLIGHT_STYLE = "stroke: #ff00ff; stroke-width: 3px;"
"""Outline of the highlighted nodes; replaces the tracked outline."""


def tree_index_at(
    ts: tskit.TreeSequence,
    position: float,
    breakpoints: np.ndarray | None = None,
) -> int:
    """Return the index of the tree that covers a genome position.

    Args:
        ts: Tree sequence to look in.
        position: Position along the genome, in the units of the tree
            sequence.
        breakpoints: The tree breakpoints of `ts`, as returned by
            `ts.breakpoints(as_array=True)`. Pass them when looking up
            many positions: `tskit` copies the whole array on each call.

    Returns:
        Zero-based tree index.

    Raises:
        ValueError: If `position` is outside `[0, sequence_length)`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=10).tree_sequence
        >>> tree_index_at(ts, 3)
        0
    """
    if not 0 <= position < ts.sequence_length:
        raise ValueError(
            f"position {position} is outside the sequence "
            f"[0, {ts.sequence_length})"
        )
    if breakpoints is None:
        breakpoints = ts.breakpoints(as_array=True)
    return int(np.searchsorted(breakpoints, position, side="right")) - 1


def tree_indices(
    ts: tskit.TreeSequence, first: int, count: int = 1
) -> list[int]:
    """Return the indices of `count` consecutive trees from `first`.

    Args:
        ts: Tree sequence to look in.
        first: Index of the first tree.
        count: Number of trees; at least 1.

    Returns:
        The indices `first, first + 1, ...`, `count` of them.

    Raises:
        ValueError: If `first` is negative, `count` is below 1, or the
            trees do not all exist.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> tree_indices(ts, 0)
        [0]
    """
    if count < 1:
        raise ValueError(f"the number of trees must be at least 1: {count}")
    if first < 0 or first + count > ts.num_trees:
        raise ValueError(
            f"trees {first} to {first + count - 1} are not all in the tree "
            f"sequence, which has {ts.num_trees} tree(s)"
        )
    return list(range(first, first + count))


def sample_nodes(ts: tskit.TreeSequence, nodes: Iterable[int]) -> list[int]:
    """Return those of the nodes that are samples of the tree sequence.

    `tskit` accepts only samples as tracked samples, while other nodes
    (for example the ancestors listed for an individual) can still be styled.

    Args:
        ts: Tree sequence that the nodes belong to.
        nodes: Node ids, in any order, possibly repeated or not in `ts`.

    Returns:
        The ids that are sample nodes of `ts`, sorted and without repeats.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> sample_nodes(ts, [6, 2, 0, 2, 99])
        [0, 2]
    """
    candidates = np.unique(np.asarray(list(nodes), dtype=np.int64))
    candidates = candidates[(candidates >= 0) & (candidates < ts.num_nodes)]
    is_sample = (ts.nodes_flags[candidates] & tskit.NODE_IS_SAMPLE) != 0
    return [int(node) for node in candidates[is_sample]]


def node_css(
    colors: Mapping[int, str],
    tracked: Iterable[int] = (),
    highlighted: Iterable[int] = (),
) -> str:
    """Build the style sheet for the nodes of a tree drawn by `draw_svg`.

    Args:
        colors: Fill colour of nodes, keyed by node id. Nodes without an
            entry keep the default fill.
        tracked: Nodes to outline in black (the selected samples).
        highlighted: Nodes to outline in magenta and thicker. This replaces
            the outline of a tracked node.

    Returns:
        A string for the `style` argument of `draw_svg`, with one rule per
        node that has a colour or an outline.

    Examples:
        >>> node_css({0: "red"}, tracked=[0])
        '.node.n0 > .sym {fill: red; stroke: black; stroke-width: 2px;}'
    """
    declarations: dict[int, str] = {
        int(node): f"fill: {color};" for node, color in colors.items()
    }
    for node in tracked:
        declarations[int(node)] = (
            declarations.get(int(node), "") + " " + TRACKED_STYLE
        ).strip()
    for node in highlighted:
        base = declarations.get(int(node), "")
        base = base.replace(TRACKED_STYLE, "").strip()
        declarations[int(node)] = (base + " " + HIGHLIGHT_STYLE).strip()
    return " ".join(
        f".node.n{node} > .sym {{{declaration}}}"
        for node, declaration in declarations.items()
    )
