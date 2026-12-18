"""Provide ``get_heights`` function."""

from collections.abc import Callable

from localuf._schemes import streaming_heights
from localuf.type_aliases import DecodingScheme


def get_heights(
        d: int,
        global_batch_slenderness: int,
        scheme: DecodingScheme,
        get_commit_height: Callable[[int], int] | None,
        get_buffer_height: Callable[[int], int] | None,
) -> tuple[int | None, int | None, int | None]:
    """Get height inputs for ``Code.__init__`` based on decoding scheme and multipliers.
    
    
    :param d: code distance.
    :param global_batch_slenderness: the slenderness in case ``scheme == 'global batch'``.
    :param scheme: decoding scheme.
    :param get_commit_height: a function with input ``d`` that outputs commit height.
    :param get_buffer_height: a function with input ``d`` that outputs buffer height.
    """
    window_height = d*global_batch_slenderness if scheme == 'global batch' else None
    commit_height = buffer_height = None
    if scheme in ('forward', 'frugal'):
        commit_height, buffer_height = streaming_heights(d, scheme)
    if get_commit_height is not None:
        commit_height = get_commit_height(d)
    if get_buffer_height is not None:
        buffer_height = get_buffer_height(d)

    return window_height, commit_height, buffer_height
