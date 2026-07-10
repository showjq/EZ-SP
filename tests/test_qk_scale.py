import pickle

import torch

from src.utils.nn import build_qk_scale_func


def test_qk_scale_callables_are_pickleable_and_keep_behavior():
    s = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.long)

    for qk_scale in [None, 0.25, "d+g", "dg", "d", "g"]:
        fn = build_qk_scale_func(dim=16, num_heads=4, qk_scale=qk_scale)
        expected = fn(s)

        restored = pickle.loads(pickle.dumps(fn))
        actual = restored(s)

        if torch.is_tensor(expected):
            torch.testing.assert_close(actual, expected)
        else:
            assert actual == expected
