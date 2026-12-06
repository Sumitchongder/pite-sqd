
from pitesqd.hardware import _split, strict_samples


def test_split_and_strict_postselection(hub4):
    L = hub4.norb
    hf_a = hf_b = 0b0011
    good = "0" + format(hf_b, f"0{L}b") + format(hf_a, f"0{L}b")
    bad_anc = "1" + good[1:]
    bad_n = "0" + format(0b0111, f"0{L}b") + format(hf_a, f"0{L}b")
    shots = [_split(b, 1, L) for b in (good, good, bad_anc, bad_n)]
    assert shots[0] == ("0", hf_a, hf_b)
    s = strict_samples(hub4, shots)
    assert s.executions == 4 and s.accepted == 2 and s.counts.sum() == 2
