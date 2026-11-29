import numpy as np
import torch

ZERO_ID = 0
ONE_ID = 1
SEP_ID = 2

token_dict: dict[str, int] = {
    '0': ZERO_ID,
    '1': ONE_ID,
    '<sep>': SEP_ID,
}

id_to_token = {i: s for s, i in token_dict.items()}

VOCAB_SIZE = len(token_dict)

def sample_parity_inputs(
    batch_size: int, n: int, rng: np.random.Generator
) -> torch.Tensor:
    arr = rng.integers(0, 2, size=(batch_size, n))
    return torch.from_numpy(arr)


def parity_target(x: torch.Tensor) -> torch.Tensor:
    return x.sum(dim=-1) % 2


def make_batch(
    batch_size: int, n: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    x = sample_parity_inputs(batch_size, n, rng)
    sep = torch.full((batch_size, 1), SEP_ID, dtype=x.dtype)
    tokens = torch.cat([x, sep], dim=-1)
    targets = parity_target(x)
    return tokens, targets

def decode(ids: torch.Tensor) -> str:
    return ''.join(id_to_token[int(i)] for i in ids)


# def main():
#     rng = np.random.default_rng(0)
#     tokens, targets = make_batch(100, 100, rng)
#     for row, y in zip(tokens, targets):
#         print(decode(row), '->', int(y))
#
# if __name__ == '__main__':
#     main()