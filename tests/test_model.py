import torch
from model import GPT, Config


def small():
    return GPT(Config(vocab_size=100, n_layer=2, n_head=2, n_embd=32,
                      block_size=16, dropout=0.0)).eval()


def test_causal():
    # changing future tokens must not change the predictions for earlier ones
    m = small()
    a = torch.randint(0, 100, (1, 10))
    b = a.clone()
    b[0, 7:] = torch.randint(0, 100, (3,))
    la, _, _ = m(a)
    lb, _, _ = m(b)
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-5)


def test_kv_cache_matches():
    # one step with the cache must equal the full computation
    m = small()
    x = torch.randint(0, 100, (1, 8))
    full, _, _ = m(x)
    _, _, past = m(x[:, :7])
    step, _, _ = m(x[:, 7:], past=past)
    assert torch.allclose(full[:, -1], step[:, -1], atol=1e-4)


def test_initial_loss_is_log_vocab():
    import math
    m = small()
    x = torch.randint(0, 100, (4, 12))
    _, loss, _ = m(x, x)
    assert abs(loss.item() - math.log(100)) < 0.5