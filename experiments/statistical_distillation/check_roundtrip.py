import numpy as np
import jarvis_distill as d
import jarvis_probabilistic as p

def main():
    cases = [
        np.arange(256, dtype=np.uint8),
        np.tile(np.array([12, 90, 32], np.uint8), 100),
        np.random.default_rng(17).integers(0, 256, 1000, dtype=np.uint8),
    ]
    checked = 0
    for x in cases:
        for blob in d.base(x).values():
            assert d.unpack(blob) == x.tobytes()
            checked += 1
        for lag, phase in [(1, 1), (3, 3), (8, 2)]:
            table = d.fit(x, lag, phase)
            assert d.unpack(d.pack(x, lag, phase, table)) == x.tobytes()
            ct = p.counts(x, lag, phase)
            f = p.quant((ct + .5) / (ct.sum(1, keepdims=True) + 128))
            assert p.unpack(p.pack(x, lag, phase, f)) == x.tobytes()
            checked += 2
    print(f"{checked} round trips passed")

if __name__ == "__main__":
    main()
