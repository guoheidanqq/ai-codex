"""2D sinusoidal position embeddings in a DiT-friendly layout."""

from __future__ import annotations

import math
from typing import Sequence, Tuple


Shape4D = Tuple[int, int, int, int]


def _as_spatial_shape(x: Sequence[int] | Shape4D) -> Shape4D:
    """Extract a `(batch, channels, height, width)` shape tuple."""
    if len(x) != 4:
        raise ValueError(f"Expected a 4D shape tuple, got {x!r}.")
    return tuple(int(v) for v in x)  # type: ignore[return-value]



def get_1d_sincos_pos_embed(embed_dim: int, position: float) -> list[float]:
    """Create a standard 1D sinusoidal embedding for a single position."""
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}.")

    embedding: list[float] = []
    for index in range(embed_dim // 2):
        omega = 1.0 / (10000.0 ** (index / (embed_dim / 2.0)))
        angle = position * omega
        embedding.append(math.sin(angle))
    for index in range(embed_dim // 2):
        omega = 1.0 / (10000.0 ** (index / (embed_dim / 2.0)))
        angle = position * omega
        embedding.append(math.cos(angle))
    return embedding



def get_2d_sincos_pos_embed(
    embed_dim: int,
    height: int,
    width: int,
    *,
    batch_size: int | None = None,
    flatten: bool = True,
) -> list:
    """Create a 2D sinusoidal embedding for a DiT token grid.

    The embedding splits the channel dimension evenly across the height and
    width coordinates, matching the common DiT / ViT-style construction.
    """
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}.")
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {(height, width)}.")

    half_dim = embed_dim // 2
    grid = []
    for h in range(height):
        row = []
        emb_h = get_1d_sincos_pos_embed(half_dim, float(h))
        for w in range(width):
            emb_w = get_1d_sincos_pos_embed(half_dim, float(w))
            row.append(emb_h + emb_w)
        grid.append(row)

    pos_embed: list = [token for row in grid for token in row] if flatten else grid

    if batch_size is not None:
        pos_embed = [
            [token[:] for token in pos_embed] if flatten else [[token[:] for token in row] for row in pos_embed]
            for _ in range(batch_size)
        ]

    return pos_embed



def dit_2d_sincos_pos_embed(x: Sequence[int] | Shape4D, embed_dim: int) -> list[list[list[float]]]:
    """Convenience wrapper for a latent shaped like `(B, C, H, W)`."""
    batch, _channels, height, width = _as_spatial_shape(x)
    return get_2d_sincos_pos_embed(embed_dim, height, width, batch_size=batch, flatten=True)


if __name__ == "__main__":
    shape = (2, 4, 32, 32)
    pos_embed = dit_2d_sincos_pos_embed(shape, embed_dim=64)
    print("input shape:", shape)
    print("pos_embed shape:", (len(pos_embed), len(pos_embed[0]), len(pos_embed[0][0])))
    print("first token[:8]:", [round(value, 6) for value in pos_embed[0][0][:8]])
    print("last token[:8]:", [round(value, 6) for value in pos_embed[0][-1][:8]])
