"""Fast mode: cheaper, less faithful versions of the costliest components.

`fast.enabled` switches every component; a component's own entry
overrides it unless null.

`rendering`
    Every electrode is drawn as an ellipse, none by per-voxel scatter.
`merging`
    One phosphene per electrode: no tissue-level merging of recruited
    volumes. Electrodes still sum their fields.
"""
from typing import List, Mapping

COMPONENTS = ('rendering', 'merging')


def is_fast(params: Mapping, component: str) -> bool:
    """Whether `component` runs its fast version."""
    if component not in COMPONENTS:
        raise ValueError(f"Unknown fast-mode component {component!r}; "
                         f"expected one of {', '.join(COMPONENTS)}.")
    choice = params['fast'][component]
    return bool(params['fast']['enabled'] if choice is None else choice)


def fast_components(params: Mapping) -> List[str]:
    """The components running their fast version."""
    return [name for name in COMPONENTS if is_fast(params, name)]
