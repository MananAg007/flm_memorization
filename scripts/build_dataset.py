"""Build the training pool for one distribution.

A run with training-set size D trains on the first D rows of the pool.

  python scripts/build_dataset.py palindrome --length 16 --v 16 --pool-size 1000000 --cache-dir /path/to/datasets/palindrome
  python scripts/build_dataset.py permutation --n 16 --pool-size 1000000 --cache-dir /path/to/datasets/permutation
  python scripts/build_dataset.py dyck --length 16 --k 8 --pool-size 1000000 --cache-dir /path/to/datasets/dyck
"""

import argparse
import itertools
import math
import os
import sys

import numpy as np
import omegaconf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import dataloader  # noqa: E402


def palindrome_pool(length, v, pool_size, seed):
    """Distinct uniform first halves, each mirrored."""
    half = length // 2
    support = v ** half
    if pool_size > support // 10:
        raise ValueError(f'pool_size={pool_size} is too large for the support {support}.')
    rng = np.random.default_rng(seed)
    seen, idx = set(), []
    while len(idx) < pool_size:
        for x in rng.integers(0, support, size=pool_size - len(idx)).tolist():
            if x not in seen:
                seen.add(x)
                idx.append(x)
    idx = np.asarray(idx[:pool_size], dtype=np.int64)
    digits = (idx[:, None] // v ** np.arange(half - 1, -1, -1)) % v
    return np.concatenate([digits, digits[:, ::-1]], axis=1).astype(np.int64)


def permutation_pool(n, pool_size, seed):
    """Distinct uniform permutations of {0..n-1}."""
    rng = np.random.default_rng(seed)
    pool_size = min(pool_size, math.factorial(n))
    if math.factorial(n) <= 5_000_000:
        perms = np.asarray(list(itertools.permutations(range(n))), dtype=np.int64)
        return perms[rng.permutation(perms.shape[0])[:pool_size]]
    seen, rows = set(), []
    while len(rows) < pool_size:
        p = rng.permutation(n).astype(np.int64)
        if p.tobytes() not in seen:
            seen.add(p.tobytes())
            rows.append(p)
    return np.stack(rows)


def _dyck_shapes(n, count, rng):
    """Uniform Dyck paths by rejection over random step orders (True = open)."""
    base = np.concatenate([np.ones(n, dtype=np.int8), -np.ones(n, dtype=np.int8)])
    out, have = [], 0
    while have < count:
        batch = min(2_000_000, max(1024, int((count - have) * (n + 1) * 1.2)))
        steps = rng.permuted(np.tile(base, (batch, 1)), axis=1)
        ok = steps.cumsum(axis=1).min(axis=1) >= 0
        out.append(steps[ok])
        have += int(ok.sum())
    return np.concatenate(out)[:count] > 0


def dyck_pool(length, k, pool_size, seed):
    """Distinct uniform Dyck-K words. Token t opens type t, token K + t closes it."""
    n = length // 2
    support = math.comb(2 * n, n) // (n + 1) * k ** n
    if pool_size > support // 10:
        raise ValueError(f'pool_size={pool_size} is too large for the support {support}.')
    rng = np.random.default_rng(seed)
    seen, rows = set(), []
    while len(rows) < pool_size:
        want = pool_size - len(rows)
        shapes = _dyck_shapes(n, want, rng).tolist()
        types = rng.integers(0, k, size=(want, n)).tolist()
        for shape, tps in zip(shapes, types):
            stack, word, ti = [], [], 0
            for is_open in shape:
                if is_open:
                    word.append(tps[ti])
                    stack.append(tps[ti])
                    ti += 1
                else:
                    word.append(k + stack.pop())
            key = tuple(word)
            if key not in seen:
                seen.add(key)
                rows.append(word)
    return np.asarray(rows[:pool_size], dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', choices=['palindrome', 'permutation', 'dyck'])
    p.add_argument('--length', type=int, help='palindrome, dyck')
    p.add_argument('--v', type=int, help='palindrome vocabulary')
    p.add_argument('--n', type=int, help='permutation length')
    p.add_argument('--k', type=int, help='dyck bracket types')
    p.add_argument('--pool-size', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--force', action='store_true', help='rebuild an existing pool')
    a = p.parse_args()

    cfg = {'data_seed': a.seed, 'cache_dir': a.cache_dir}
    if a.task == 'palindrome':
        cfg.update(palindrome_length=a.length, palindrome_v=a.v, palindrome_pool_size=a.pool_size)
        build = lambda: palindrome_pool(a.length, a.v, a.pool_size, a.seed)
    elif a.task == 'permutation':
        cfg.update(permutation_n=a.n, permutation_pool_size=a.pool_size)
        build = lambda: permutation_pool(a.n, a.pool_size, a.seed)
    else:
        cfg.update(dyck_length=a.length, dyck_k=a.k, dyck_pool_size=a.pool_size)
        build = lambda: dyck_pool(a.length, a.k, a.pool_size, a.seed)
    if None in cfg.values():
        p.error(f'missing arguments for {a.task}')
    if a.task != 'permutation' and a.length % 2:
        p.error('--length must be even')

    save_dir = getattr(dataloader, f'{a.task}_save_dir')(omegaconf.OmegaConf.create(cfg))
    path = os.path.join(save_dir, 'pool.npy')
    if os.path.exists(path) and not a.force:
        print(f'{path} exists')
        return
    pool = build()
    os.makedirs(save_dir, exist_ok=True)
    np.save(path + '.tmp.npy', pool)
    os.replace(path + '.tmp.npy', path)
    print(f'wrote {len(pool)} sequences to {path}')


if __name__ == '__main__':
    main()
