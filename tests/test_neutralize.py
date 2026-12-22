"""CPU tests for the encoder sink neutralisation (frame rule + hook plumbing on a dummy tower)."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tfo5.interventions import neutralize_frames, EncoderNeutralize


def test_rule_interior_and_edge():
    torch.manual_seed(0); h = torch.randn(10, 4); h = h / h.norm(dim=-1, keepdim=True)
    h[3] *= 40.0; h[9] *= 40.0                       # interior outlier and last-frame outlier
    h2, n, pos = neutralize_frames(h, 5.0)
    assert n == 2 and pos == [3, 9]
    assert torch.allclose(h2[3], 0.5 * (h[2] + h[4])) and torch.allclose(h2[9], h[8])
    assert torch.equal(h2[[0, 1, 2, 4, 5, 6, 7, 8]], h[[0, 1, 2, 4, 5, 6, 7, 8]])
    h3, n3, _ = neutralize_frames(h2, 5.0); assert n3 == 0 and torch.equal(h3, h2)


def test_adjacent_outliers_bridge():
    h = torch.ones(6, 3); h[2] *= 50; h[3] *= 50
    h2, n, pos = neutralize_frames(h, 5.0); assert n == 2 and pos == [2, 3]
    assert torch.allclose(h2[2], torch.ones(3)) and torch.allclose(h2[3], torch.ones(3))


class _L(torch.nn.Module):
    def forward(self, x): return (x, None)
class _Tower(torch.nn.Module):
    def __init__(self): super().__init__(); self.layers = torch.nn.ModuleList([_L(), _L(), _L()])
    def forward(self, x):
        for l in self.layers: x = l(x)[0]
        return x
class _AD: pass


def test_hook_sites():
    ad = _AD(); ad.audio_tower = _Tower(); x = torch.ones(1, 8, 3); x[0, 5] *= 30
    for site, hit in [("last", 1), ("all", 1)]:        # a non-residual dummy: once fixed at layer 0, later layers see nothing (all) / only the last layer acts (last)
        en = EncoderNeutralize(ad, site); en.begin(); y = ad.audio_tower(x); st = en.finish(); en.remove()
        assert torch.allclose(y[0, 5], torch.ones(3)), site
        assert st["n_out_total"] == 1 and st["layers_hit"] == hit, (site, st)
        assert st["first_layer_hit"] == (2 if site == "last" else 0)
    y0 = ad.audio_tower(x); assert y0[0, 5, 0] == 30     # hooks removed


if __name__ == "__main__":
    test_rule_interior_and_edge(); test_adjacent_outliers_bridge(); test_hook_sites(); print("ok")
