import math
import os
import typing

import numpy as np
import torch

import utils

LOGGER = utils.get_logger(__name__)


class PermutationTokenizer:
    """Tokenizer for the unconditional permutation task (headless).

    For a permutation number ``n`` the data distribution is the ``n!``
    permutations of ``{0, .., n-1}``. Each example is a single permutation
    with no special tokens at all:

      input_ids:      perm(n)          (n tokens)
      attention_mask: [1 .. perm .. 1] (all n supervised)

    ``n`` is *both* the vocabulary size and the sequence length, so increasing
    ``n`` cleanly scales the difficulty of the global "every symbol appears
    exactly once" constraint. There is no BOS/EOS: the whole length-``n``
    sequence is data, so every position is noised and supervised.
    """

    def __init__(self, n):
        self.n = int(n)
        self.vocab_size = self.n            # symbols 0..n-1 only
        self.bos_token_id = None
        self.eos_token_id = None
        self.pad_token_id = None
        self.mask_token = None
        self.mask_token_id = None
        self.seq_len = self.n              # length of the permutation

    def __len__(self):
        return self.vocab_size

    def decode(self, token_ids):
        return ' '.join(str(int(t)) for t in token_ids)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(seq) for seq in sequences]


def permutation_save_dir(data_cfg):
    """Cache dir for the master pool. Keyed on everything but D, so a D sweep
    slices one shared pool and the training sets are nested."""
    n = int(data_cfg.permutation_n)
    pool = int(data_cfg.permutation_pool_size)
    seed = int(data_cfg.data_seed)
    return f'{data_cfg.cache_dir}/permutation_N{n}_pool{pool}_seed{seed}'


def load_permutation_pool(data_cfg):
    """Load the master pool. Built offline by scripts/build_dataset.py
    -- never generated here, so concurrent jobs cannot race on it."""
    save_dir = permutation_save_dir(data_cfg)
    pool_path = os.path.join(save_dir, 'pool.npy')
    if not utils.fsspec_exists(pool_path):
        raise FileNotFoundError(
            f'No permutation pool at {save_dir}. Build it first:\n'
            f'  python scripts/build_dataset.py permutation '
            f'--n {int(data_cfg.permutation_n)} '
            f'--pool-size {int(data_cfg.permutation_pool_size)} '
            f'--seed {int(data_cfg.data_seed)} '
            f'--cache-dir {data_cfg.cache_dir}')
    LOGGER.info(f'Loading permutation pool from {save_dir}.')
    return np.load(pool_path)


def permutation_train_set(data_cfg):
    """The D permutations this run trains on: the first D of the master pool."""
    train_pool = load_permutation_pool(data_cfg)
    D = int(data_cfg.permutation_d)
    if D > train_pool.shape[0]:
        raise ValueError(
            f'permutation_d={D} exceeds the master pool size '
            f'{train_pool.shape[0]}; raise data.permutation_pool_size.')
    return train_pool[:D]


# Rows per training epoch. Only sets how often the epoch boundary (reshuffle)
# falls -- the training length is trainer.max_steps.
EPOCH_SIZE = 100_000


class PoolDataset(torch.utils.data.Dataset):
    """A fixed set of D sequences repeated to ``epoch_size`` rows, so that D
    does not change the batch size."""

    def __init__(self, rows, epoch_size=None):
        self.rows = np.ascontiguousarray(rows, dtype=np.int64)
        self.D, self.length = self.rows.shape
        self.epoch_size = max(int(epoch_size), self.D) if epoch_size else self.D

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, i):
        return {
            'input_ids': torch.from_numpy(self.rows[i % self.D].copy()),
            'attention_mask': torch.ones(self.length, dtype=torch.long),
        }


class DyckTokenizer:
    """Tokenizer for the unconditional Dyck-K task (headless).

    For ``k`` bracket types and an even ``length`` the data distribution is the
    ``Catalan(length/2) * k^(length/2)`` well-formed words. Each example is a
    single word with no special tokens:

      input_ids:      dyck word    (length tokens)
      attention_mask: all ones     (every position supervised)

    Encoding: token ``t`` is an OPEN bracket of type ``t`` for ``t < k``, and a
    CLOSE bracket of type ``t - k`` for ``t >= k``. So the vocabulary is ``2k``.
    At the default length=16, k=8 the vocabulary equals the sequence length,
    matching the permutation task's headless shape.
    """

    def __init__(self, length, k):
        self.length = int(length)
        self.k = int(k)
        self.vocab_size = 2 * self.k
        self.bos_token_id = None
        self.eos_token_id = None
        self.pad_token_id = None
        self.mask_token = None
        self.mask_token_id = None
        self.seq_len = self.length

    def __len__(self):
        return self.vocab_size

    def decode(self, token_ids):
        # Open types render as '(0', closes as '0)', so a word reads back.
        out = []
        for t in token_ids:
            t = int(t)
            out.append(f'({t}' if t < self.k else f'{t - self.k})')
        return ' '.join(out)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(seq) for seq in sequences]


def dyck_save_dir(data_cfg):
    """Cache dir for the master pool. Keyed on everything but D, so a D sweep
    slices one shared pool and the training sets are nested (D4)."""
    length = int(data_cfg.dyck_length)
    k = int(data_cfg.dyck_k)
    pool = int(data_cfg.dyck_pool_size)
    seed = int(data_cfg.data_seed)
    return f'{data_cfg.cache_dir}/dyck_L{length}_K{k}_pool{pool}_seed{seed}'


def load_dyck_pool(data_cfg):
    """Load the master pool. Built offline by scripts/build_dataset.py --
    never generated here, so concurrent jobs cannot race on it."""
    save_dir = dyck_save_dir(data_cfg)
    pool_path = os.path.join(save_dir, 'pool.npy')
    if not utils.fsspec_exists(pool_path):
        raise FileNotFoundError(
            f'No Dyck pool at {save_dir}. Build it first:\n'
            f'  python scripts/build_dataset.py dyck '
            f'--length {int(data_cfg.dyck_length)} '
            f'--k {int(data_cfg.dyck_k)} '
            f'--pool-size {int(data_cfg.dyck_pool_size)} '
            f'--seed {int(data_cfg.data_seed)} '
            f'--cache-dir {data_cfg.cache_dir}')
    LOGGER.info(f'Loading Dyck pool from {save_dir}.')
    return np.load(pool_path)


def dyck_train_set(data_cfg):
    """The D Dyck words this run trains on: the first D of the master pool."""
    train_pool = load_dyck_pool(data_cfg)
    D = int(data_cfg.dyck_d)
    if D > train_pool.shape[0]:
        raise ValueError(
            f'dyck_d={D} exceeds the master pool size '
            f'{train_pool.shape[0]}; raise data.dyck_pool_size.')
    return train_pool[:D]


class PalindromeTokenizer:
    """Tokenizer for the unconditional palindrome task (headless).

    A sequence of ``length`` tokens over ``v`` symbols is valid when
    ``x[i] == x[length-1-i]`` for every i, so the support is the ``v^(length/2)``
    mirrored halves. No special tokens; vocabulary is ``v``.
    """

    def __init__(self, length, v):
        self.length = int(length)
        self.vocab_size = int(v)
        self.bos_token_id = None
        self.eos_token_id = None
        self.pad_token_id = None
        self.mask_token = None
        self.mask_token_id = None
        self.seq_len = self.length

    def __len__(self):
        return self.vocab_size

    def decode(self, token_ids):
        return ' '.join(str(int(t)) for t in token_ids)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(seq) for seq in sequences]


def palindrome_save_dir(data_cfg):
    """Cache dir for the master pool, keyed on everything but D (nested sets)."""
    length = int(data_cfg.palindrome_length)
    v = int(data_cfg.palindrome_v)
    pool = int(data_cfg.palindrome_pool_size)
    seed = int(data_cfg.data_seed)
    return f'{data_cfg.cache_dir}/palindrome_L{length}_v{v}_pool{pool}_seed{seed}'


def load_palindrome_pool(data_cfg):
    """Load the master pool, built offline by scripts/build_dataset.py."""
    save_dir = palindrome_save_dir(data_cfg)
    pool_path = os.path.join(save_dir, 'pool.npy')
    if not utils.fsspec_exists(pool_path):
        raise FileNotFoundError(
            f'No palindrome pool at {save_dir}. Build it first:\n'
            f'  python scripts/build_dataset.py palindrome '
            f'--length {int(data_cfg.palindrome_length)} '
            f'--v {int(data_cfg.palindrome_v)} '
            f'--pool-size {int(data_cfg.palindrome_pool_size)} '
            f'--seed {int(data_cfg.data_seed)} '
            f'--cache-dir {data_cfg.cache_dir}')
    LOGGER.info(f'Loading palindrome pool from {save_dir}.')
    return np.load(pool_path)


def palindrome_train_set(data_cfg):
    """The D palindromes this run trains on: the first D of the master pool."""
    train_pool = load_palindrome_pool(data_cfg)
    D = int(data_cfg.palindrome_d)
    if D > train_pool.shape[0]:
        raise ValueError(
            f'palindrome_d={D} exceeds the master pool size '
            f'{train_pool.shape[0]}; raise data.palindrome_pool_size.')
    return train_pool[:D]


def get_dataset(name, mode, config):
    """Training: the first D rows of the pool, repeated to a fixed epoch length.
    Validation only ticks the loop, since the eval generates its own samples."""
    train_set = {'permutation': permutation_train_set,
                 'dyck': dyck_train_set,
                 'palindrome': palindrome_train_set}
    load_pool = {'permutation': load_permutation_pool,
                 'dyck': load_dyck_pool,
                 'palindrome': load_palindrome_pool}
    if name not in train_set:
        raise ValueError(f'Unknown dataset: {name}')
    if mode == 'train':
        return PoolDataset(train_set[name](config.data),
                           epoch_size=EPOCH_SIZE)
    return PoolDataset(load_pool[name](config.data)[:1])


def get_tokenizer(config):
    name = config.data.tokenizer_name_or_path
    if name == 'permutation':
        return PermutationTokenizer(int(config.data.permutation_n))
    if name == 'dyck':
        return DyckTokenizer(int(config.data.dyck_length),
                             int(config.data.dyck_k))
    if name == 'palindrome':
        return PalindromeTokenizer(int(config.data.palindrome_length),
                                   int(config.data.palindrome_v))
    raise ValueError(f'Unknown tokenizer: {name}')


def get_dataloaders(config, tokenizer):
    num_gpus = torch.cuda.device_count()
    assert (config.loader.global_batch_size
            == (config.loader.batch_size
                * config.trainer.num_nodes
                * num_gpus
                * config.trainer.accumulate_grad_batches))
    if config.loader.eval_global_batch_size % num_gpus != 0:
        raise ValueError(
            f'Eval Batch Size for {config.loader.eval_batch_size} '
            f'not divisible by {num_gpus}.')
    train_loader = torch.utils.data.DataLoader(
        get_dataset(config.data.train, 'train', config),
        batch_size=config.loader.batch_size,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        shuffle=True,
        persistent_workers=config.loader.num_workers > 0)
    train_loader.tokenizer = tokenizer
    valid_loader = torch.utils.data.DataLoader(
        get_dataset(config.data.valid, 'validation', config),
        batch_size=config.loader.eval_batch_size,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        shuffle=False)
    valid_loader.tokenizer = tokenizer
    return train_loader, valid_loader


# Samplers adapted from: https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/fault_tolerant_sampler.py


class RandomFaultTolerantSampler(torch.utils.data.RandomSampler):

    def __init__(self, *args, generator=None, **kwargs):
        # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
        # which should be reproducible if pl.seed_everything was called beforehand.
        # This means that changing the seed of the experiment will also change the
        # sampling order.
        if generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)
        kwargs.pop('shuffle', None)
        super().__init__(*args, generator=generator, **kwargs)
        self.counter = 0
        self.restarting = False

    def state_dict(self):
        return {'random_state': self.generator.get_state(),
                'counter': self.counter}

    def load_state_dict(self, state_dict):
        self.generator.set_state(state_dict.get('random_state'))
        self.counter = state_dict['counter']
        # self.start_counter = self.counter
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.

    def __iter__(self) -> typing.Iterator[int]:
        n = len(self.data_source)

        self.state = self.generator.get_state()
        indices = torch.randperm(n, generator=self.generator).tolist()

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0


class FaultTolerantDistributedSampler(torch.utils.data.DistributedSampler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counter = 0
        self.restarting = False

    def state_dict(self):
        return {'epoch': self.epoch, 'counter': self.counter}

    def load_state_dict(self, state_dict):
        self.epoch = state_dict['epoch']
        self.counter = state_dict['counter']
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.
    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # type: ignore[arg-type]
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(
                    padding_size / len(indices)))[:padding_size]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0
