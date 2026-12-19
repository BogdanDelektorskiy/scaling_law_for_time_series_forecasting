import torch

from itx.models import build_model

CFG = {"name": "iTransformer", "seq_len": 336, "pred_len": 192, "d_model": 192, "e_layers": 1,
       "n_heads": 4, "d_ff": 192, "dropout": 0.1}


def test_itransformer_shape(authors_dir):
    model = build_model(CFG, n_channels=7).eval()
    out = model(torch.randn(4, 336, 7), torch.randn(4, 336, 4))
    assert out.shape == (4, 192, 7)


def test_itransformer_uses_all_channels(authors_dir):
    """Multivariate model: changing variable 3 must change the forecast of variable 0.

    The shape of variable 3 is changed, not its level: the model normalises every variable
    by its own mean and std, so a constant shift is removed before the encoder.
    """
    torch.manual_seed(0)
    model = build_model(CFG, n_channels=7).eval()
    x, marks = torch.randn(2, 336, 7), torch.randn(2, 336, 4)
    with torch.no_grad():
        base = model(x, marks)[..., 0]
        x2 = x.clone()
        x2[..., 3] = torch.randn(2, 336)
        changed = model(x2, marks)[..., 0]
    assert not torch.allclose(base, changed, atol=1e-5)
