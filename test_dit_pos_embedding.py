import math

from dit_pos_embedding import dit_2d_sincos_pos_embed, get_2d_sincos_pos_embed


def test_dit_2d_sincos_pos_embed_for_b_4_32_32_shape():
    batch = 3
    pos_embed = dit_2d_sincos_pos_embed((batch, 4, 32, 32), embed_dim=64)

    assert len(pos_embed) == batch
    assert len(pos_embed[0]) == 32 * 32
    assert len(pos_embed[0][0]) == 64
    assert pos_embed[0] == pos_embed[1]


def test_get_2d_sincos_pos_embed_matches_grid_layout():
    pos_embed = get_2d_sincos_pos_embed(embed_dim=64, height=32, width=32, flatten=False)

    assert len(pos_embed) == 32
    assert len(pos_embed[0]) == 32
    assert len(pos_embed[0][0]) == 64

    first_token = pos_embed[0][0]
    assert all(math.isclose(value, 0.0, abs_tol=1e-6) for value in first_token[:16])
    assert all(math.isclose(value, 1.0, abs_tol=1e-6) for value in first_token[16:32])
    assert pos_embed[0][0] != pos_embed[-1][-1]
