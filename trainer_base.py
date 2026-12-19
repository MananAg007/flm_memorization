import itertools
import math
from dataclasses import dataclass

import hydra.utils
import lightning as L
import torch
import transformers

import dataloader
import models


@dataclass
class Loss:
    loss: torch.FloatTensor
    nlls: torch.FloatTensor
    prior_loss: torch.FloatTensor
    num_tokens: torch.FloatTensor


class LogLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-3  # To be consistent with SEDD: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/noise_lib.py#L56

    def forward(self, t):
        t = (1 - self.eps) * t
        alpha_t = 1 - t
        dalpha_t = - (1 - self.eps) + t * 0
        assert alpha_t.shape == dalpha_t.shape
        return dalpha_t, alpha_t


def sample_categorical(categorical_probs, temperature=1.0):
    if temperature != 1.0:
        categorical_probs = categorical_probs.pow(1.0 / temperature)
    gumbel_norm = (
        1e-10
        - (torch.rand_like(categorical_probs) + 1e-10).log())
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


def _unsqueeze(x, reference):
    return x.view(
        * x.shape,
        * ((1,) * (len(reference.shape) - len(x.shape))))


def memorization(valid_rows, train_set, support):
    """Memorization (%) as defined in the paper: the share of valid samples
    that are training points, normalized so that uniform sampling from the
    support scores 0 and sampling only training points scores 100."""
    if not valid_rows:
        return float('nan')
    mem = sum(tuple(r) in train_set for r in valid_rows) / len(valid_rows)
    base = len(train_set) / support
    return 100.0 * max(0.0, (mem - base) / (1.0 - base))


class TrainerBase(L.LightningModule):
    def __init__(
            self,
            config,
            tokenizer: transformers.PreTrainedTokenizer,
            vocab_size=None):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        if hasattr(self.config.algo, 'ignore_bos'):
            self.ignore_bos = config.algo.ignore_bos
        else:
            self.ignore_bos = False
        if hasattr(self.config.algo, 'loss_type'):
            self.loss_type = config.algo.loss_type
        self.tokenizer = tokenizer
        if vocab_size is None:
            self.vocab_size = len(self.tokenizer)
        else:
            self.vocab_size = vocab_size
        self.sampler = self.config.sampling.predictor
        self.antithetic_sampling = self.config.training.antithetic_sampling
        self.parameterization = self.config.algo.parameterization
        self.backbone = models.dit.DIT(self.config, vocab_size=self.vocab_size)

        self._pending_ema_state = None
        self.T = self.config.algo.T
        self.num_tokens = self.config.model.length
        self.softplus = torch.nn.Softplus()
        self.p_nucleus = self.config.sampling.p_nucleus
        # Noise Schedule
        self.noise = LogLinear()

        # Unconditional permutation task ([headless] perm(n)): scored by
        # generating sequences and checking (a) validity = each is a permutation
        # of {0..n-1} and (b) memorization = share of valid samples in the train set.
        self.is_permutation = getattr(self.config.data,
                                      'tokenizer_name_or_path', '') == 'permutation'
        self._permutation_pool = None    # lazily-loaded set of train perms
        # Unconditional Dyck-K task ([headless] length L over K bracket types):
        # scored the same way, with validity = the word is well-formed (balanced,
        # correctly nested, and every close matching its opener's type).
        self.is_dyck = getattr(self.config.data,
                               'tokenizer_name_or_path', '') == 'dyck'
        self._dyck_pool = None           # lazily-loaded set of train words
        # Unconditional palindrome task: validity = x[i] == x[L-1-i] for all i.
        self.is_palindrome = getattr(self.config.data,
                                     'tokenizer_name_or_path', '') == 'palindrome'
        self._palindrome_pool = None     # lazily-loaded set of train strings
        if self.config.training.ema > 0:
            self.ema = models.ema.ExponentialMovingAverage(
            self._get_parameters(),
            decay=self.config.training.ema)
        else:
            self.ema = None


        self.lr = self.config.optim.lr
        self.sampling_eps = self.config.training.sampling_eps
        self.time_conditioning = self.config.algo.time_conditioning
        self.neg_infinity = -1000000.0
        self.fast_forward_epochs = None
        self.fast_forward_batches = None
        self.target_tokens = None


    def _validate_configuration(self):
        assert self.config.algo.backbone == 'dit'
        if self.config.algo.parameterization == 'ar':
            assert not self.config.algo.time_conditioning
            assert self.config.prior.type == 'none'

        if self.parameterization in {'score', 'mean'}:
            assert self.time_conditioning
        if self.T > 0:
            assert self.parameterization != 'score'

    def q_xt(self, x, alpha_t):
        raise NotImplementedError

    def _get_parameters(self):
        return itertools.chain(self.backbone.parameters(),
                               self.noise.parameters())

    def _eval_mode(self):
        if self.ema and not self.config.eval.disable_ema:
            print('Copying EMA parameters to model')
            self.ema.store(self._get_parameters())
            self.ema.copy_to(self._get_parameters())
        else:
            print('No EMA parameters')
        self.backbone.eval()
        self.noise.eval()

    def _train_mode(self):
        if self.ema:
            self.ema.restore(self._get_parameters())
        self.backbone.train()
        self.noise.train()

    def load_state_dict(self, state_dict, strict=True):
        if any('_orig_mod' in k for k in state_dict.keys()):
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace('._orig_mod.', '.')
                new_state_dict[new_key] = v
            state_dict = new_state_dict
        
        if hasattr(self, 'teacher_model') and self.teacher_model is not None:
            filtered_state_dict = {}
            for k, v in state_dict.items():
                if not k.startswith('teacher_model.'):
                    filtered_state_dict[k] = v
            state_dict = filtered_state_dict

        ret = super().load_state_dict(state_dict, strict=strict)
        
        if self.ema:
            ema_sd = getattr(self, "_pending_ema_state", None)
            ema_loaded = False

            if ema_sd is not None:
                try:
                    self.ema.load_state_dict(ema_sd)
                    current_params = list(self._get_parameters())

                    if len(self.ema.shadow_params) == len(current_params):
                        shapes_match = all(
                            s.shape == p.shape
                            for s, p in zip(self.ema.shadow_params, current_params)
                        )
                        if shapes_match:
                            ema_loaded = True
                        else:
                            print("[WARNING] EMA shape mismatch - will reinitialize from loaded weights")
                    else:
                        print("[WARNING] EMA count mismatch - will reinitialize from loaded weights")

                except Exception as e:
                    print(f"[WARNING] Failed to load EMA after weights load: {e}")

            if not ema_loaded:
                print("Initializing EMA from loaded model weights")
                import models.ema
                self.ema = models.ema.ExponentialMovingAverage(
                    list(self._get_parameters()),
                    decay=self.config.training.ema
                )

            self._pending_ema_state = None

        return ret

    def on_load_checkpoint(self, checkpoint):
        if self.ema:
            self._pending_ema_state = checkpoint.get('ema', None)
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py#L41
        self.fast_forward_epochs = checkpoint['loops'][
            'fit_loop']['epoch_progress']['current']['completed']
        self.fast_forward_batches = checkpoint['loops'][
            'fit_loop']['epoch_loop.batch_progress'][
            'current']['completed']

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/tasks/seq.py
        # ['epoch_loop.batch_progress']['total']['completed']
        # is 1 iteration behind, so we're using the optimizer's progress.
        checkpoint['loops']['fit_loop'][
            'epoch_loop.batch_progress']['total'][
            'completed'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['total'][
            'completed'] * self.trainer.accumulate_grad_batches
        checkpoint['loops']['fit_loop'][
            'epoch_loop.batch_progress']['current'][
            'completed'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['current'][
            'completed'] * self.trainer.accumulate_grad_batches
        # _batches_that_stepped tracks the number of global steps,
        # not the number of local steps, so we don't multiply with
        # self.trainer.accumulate_grad_batches here.
        checkpoint['loops']['fit_loop'][
            'epoch_loop.state_dict'][
            '_batches_that_stepped'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['total']['completed']
        if 'sampler' not in checkpoint.keys():
            checkpoint['sampler'] = {}
        if hasattr(self.trainer.train_dataloader.sampler,
                   'state_dict'):
            sampler_state_dict = self.trainer.\
                train_dataloader.sampler.state_dict()
            checkpoint['sampler'][
                'random_state'] = sampler_state_dict.get(
                'random_state', None)
        else:
            checkpoint['sampler']['random_state'] = None

    def on_train_start(self):
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)
        # Adapted from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py
        distributed = (
            self.trainer._accelerator_connector.use_distributed_sampler
            and self.trainer._accelerator_connector.is_distributed)
        if distributed:
            sampler_cls = dataloader.FaultTolerantDistributedSampler
        else:
            sampler_cls = dataloader.RandomFaultTolerantSampler
        updated_dls = []
        for dl in self.trainer.fit_loop._combined_loader.flattened:
            if hasattr(dl.sampler, 'shuffle'):
                dl_sampler = sampler_cls(dl.dataset, shuffle=dl.sampler.shuffle)
            else:
                dl_sampler = sampler_cls(dl.dataset)
            if (distributed
                and self.fast_forward_epochs is not None
                    and self.fast_forward_batches is not None):
                dl_sampler.load_state_dict({'epoch': self.fast_forward_epochs, 'counter': (self.fast_forward_batches * self.config.loader.batch_size)})
            updated_dls.append(
                torch.utils.data.DataLoader(
                    dl.dataset,
                    batch_size=self.config.loader.batch_size,
                    num_workers=self.config.loader.num_workers,
                    pin_memory=self.config.loader.pin_memory,
                    sampler=dl_sampler,
                    shuffle=False,
                    persistent_workers=self.config.loader.num_workers > 0))
        self.trainer.fit_loop._combined_loader.flattened = updated_dls

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema:
            self.ema.update(self._get_parameters())

    def _process_sigma(self, sigma):
        raise NotImplementedError

    def _process_model_output(self, model_output, xt, sigma):
        raise NotImplementedError

    def forward(self, xt, sigma, sigma_prime=None, use_jvp_attn=False):

        sigma = self._process_sigma(sigma)
        if sigma_prime is not None:
            sigma_prime = self._process_sigma(sigma_prime)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
            model_output = self.backbone(xt, sigma, sigma_prime, use_jvp_attn=use_jvp_attn)
        
        return self._process_model_output(
            model_output=model_output, xt=xt, sigma=sigma)

    def training_step(self, batch, batch_idx):
        current_accumulation_step = (
            batch_idx % self.trainer.accumulate_grad_batches)

        losses = self._loss(batch['input_ids'],
                            batch['attention_mask'],
                            current_accumulation_step,
                            train_mode=True,
                            xT=None if 'xT' not in batch else batch['xT'],
                            given_t=batch['given_t'] if 'given_t' in batch else None,
                            not_sampling_t=self.config.training.not_sampling_t
                            )
        self.log(name='trainer/loss',
                 value=losses.loss.item(),
                 on_step=True,
                 on_epoch=False,
                 sync_dist=True)
        return losses.loss

    def on_validation_epoch_start(self):
        self._eval_mode()

    def validation_step(self, batch, batch_idx):
        return None

    def _load_permutation_pool(self):
        """Load the D training permutations as a ``set`` of tuples (for the
        memorization metric). Cached after the first call."""
        if self._permutation_pool is not None:
            return self._permutation_pool
        codes = dataloader.permutation_train_set(self.config.data)  # (D, n)
        self._permutation_pool = set(map(tuple, codes.tolist()))
        return self._permutation_pool

    def _evaluate_permutation(self, num_steps):
        """Permutation eval: generate sequences and log
        validity/memorization.

        - val/validity      (%, of generated): valid permutations of {0..n-1}.
        - val/memorization  (%, of VALID): see ``memorization``. NaN when no
          sample is valid.
        """
        n = self.num_tokens                      # headless: length == n
        gen = []
        for _ in range(int(self.config.sampling.num_sample_batches)):
            samples = self.generate_samples(
                num_samples=self.config.loader.eval_batch_size,
                num_steps=num_steps)             # (B, n)
            gen.append(samples.to(torch.long))
        codes = torch.cat(gen, dim=0)            # (S, n)
        S = codes.shape[0]

        # Validity: sorted rows equal [0, 1, .., n-1].
        ref = torch.arange(n, device=codes.device)
        sorted_codes, _ = torch.sort(codes, dim=1)
        valid_mask = (sorted_codes == ref.unsqueeze(0)).all(dim=1)  # (S,)
        validity = 100.0 * valid_mask.float().mean().item()

        pool = self._load_permutation_pool()
        valid_rows = codes[valid_mask].cpu().tolist()
        num_valid = len(valid_rows)
        mem = memorization(valid_rows, pool, math.factorial(n))

        for key, val in [('val/validity', validity),
                         ('val/memorization', mem)]:
            self.log(key, val, on_epoch=True, on_step=False, sync_dist=True)
        if self.trainer.global_rank == 0:
            print(f"[permutation step={self.global_step}] "
                  f"validity={validity:.2f}% (of {S} generated) "
                  f"memorization={mem:.2f}% "
                  f"(of {num_valid} valid)")
            print(f"  sample: {self.tokenizer.decode(codes[0].tolist())}")
        return validity

    def _load_dyck_pool(self):
        """Load the D training Dyck words as a ``set`` of tuples (for the
        memorization metric). Cached after the first call."""
        if self._dyck_pool is not None:
            return self._dyck_pool
        codes = dataloader.dyck_train_set(self.config.data)   # (D, L)
        self._dyck_pool = set(map(tuple, codes.tolist()))
        return self._dyck_pool

    def _evaluate_dyck(self, num_steps):
        """Dyck-K eval: validity / memorization.

        - val/validity     (%, of generated): well-formed words -- balanced,
          correctly nested, and every close matches its opener's type.
        - val/memorization (%, of VALID): see ``memorization``.
        """
        K = int(self.config.data.dyck_k)
        gen = []
        for _ in range(int(self.config.sampling.num_sample_batches)):
            samples = self.generate_samples(
                num_samples=self.config.loader.eval_batch_size,
                num_steps=num_steps)             # (B, L)
            gen.append(samples.to(torch.long))
        codes = torch.cat(gen, dim=0)            # (S, L)
        S = codes.shape[0]

        # Shape: opens (< K) are +1, closes are -1. Well-nested iff every prefix
        # sum is >= 0 and the total is 0.
        steps = torch.where(codes < K, 1, -1)
        prefix = steps.cumsum(dim=1)
        shape_mask = (prefix.min(dim=1).values >= 0) & (prefix[:, -1] == 0)

        # Types need a stack, so check them in Python -- only over the
        # shape-valid rows, which is at most a few thousand length-16 lists.
        rows = codes.cpu().tolist()
        valid_mask = torch.zeros_like(shape_mask)
        for i, ok_shape in enumerate(shape_mask.tolist()):
            if not ok_shape:
                continue
            stack = []
            for t in rows[i]:
                if t < K:
                    stack.append(t)
                elif stack.pop() != t - K:
                    break
            else:
                valid_mask[i] = True

        validity = 100.0 * valid_mask.float().mean().item()

        pool = self._load_dyck_pool()
        valid_rows = codes[valid_mask].cpu().tolist()
        num_valid = len(valid_rows)
        n_pairs = codes.shape[1] // 2
        support = math.comb(2 * n_pairs, n_pairs) // (n_pairs + 1) * K ** n_pairs
        mem = memorization(valid_rows, pool, support)

        for key, val in [('val/validity', validity),
                         ('val/memorization', mem)]:
            self.log(key, val, on_epoch=True, on_step=False, sync_dist=True)
        if self.trainer.global_rank == 0:
            print(f"[dyck step={self.global_step}] "
                  f"validity={validity:.2f}% (of {S} generated) "
                  f"memorization={mem:.2f}% "
                  f"(of {num_valid} valid)")
            print(f"  sample: {self.tokenizer.decode(codes[0].tolist())}")
        return validity

    def _evaluate_palindrome(self, num_steps):
        """Palindrome eval: validity / memorization.

        - val/validity     (%, of generated): x[i] == x[L-1-i] for every i.
        - val/memorization (%, of VALID): see ``memorization``.
        """
        gen = []
        for _ in range(int(self.config.sampling.num_sample_batches)):
            samples = self.generate_samples(
                num_samples=self.config.loader.eval_batch_size,
                num_steps=num_steps)
            gen.append(samples.to(torch.long))
        codes = torch.cat(gen, dim=0)
        S, L = codes.shape
        pairs = codes[:, :L // 2] == codes.flip(1)[:, :L // 2]
        valid_mask = pairs.all(dim=1)
        validity = 100.0 * valid_mask.float().mean().item()

        if self._palindrome_pool is None:
            rows = dataloader.palindrome_train_set(self.config.data)
            self._palindrome_pool = set(map(tuple, rows.tolist()))
        valid_rows = codes[valid_mask].cpu().tolist()
        num_valid = len(valid_rows)
        support = int(self.config.data.palindrome_v) ** (L // 2)
        mem = memorization(valid_rows, self._palindrome_pool, support)

        for key, val in [('val/validity', validity),
                         ('val/memorization', mem)]:
            self.log(key, val, on_epoch=True, on_step=False, sync_dist=True)
        if self.trainer.global_rank == 0:
            print(f"[palindrome step={self.global_step}] "
                  f"validity={validity:.2f}% (of {S} generated) "
                  f"memorization={mem:.2f}% "
                  f"(of {num_valid} valid)")
        return validity

    def on_validation_epoch_end(self):
        if ((self.config.eval.compute_perplexity_on_sanity
             or not self.trainer.sanity_checking)
                and self.config.eval.generate_samples):
            num_steps = int(self.config.sampling.steps)
            if self.is_permutation:
                self._evaluate_permutation(num_steps)
            elif self.is_dyck:
                self._evaluate_dyck(num_steps)
            elif self.is_palindrome:
                self._evaluate_palindrome(num_steps)
        self._train_mode()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self._get_parameters(),
            lr=self.config.optim.lr,
            betas=(self.config.optim.beta1,
                    self.config.optim.beta2),
            eps=self.config.optim.eps,
            weight_decay=self.config.optim.weight_decay)

        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer)
        scheduler_dict = {'scheduler': scheduler,
                          'interval': 'step',
                          'monitor': 'val/loss',
                          'name': 'trainer/lr'}
        return [optimizer], [scheduler_dict]

    def generate_samples(self, num_samples, num_steps, eps, xT, given_t):
        raise NotImplementedError

    def _process_model_input(self, x0, valid_tokens):
        raise NotImplementedError

    def nll(self, input_tokens, output_tokens,
            current_accumulation_step=None, train_mode=False):
        raise NotImplementedError

    def _loss(self, x0, valid_tokens,
              current_accumulation_step=None,
              train_mode=False,
              xT=None, given_t=None, not_sampling_t=False):
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(
            x0, valid_tokens)
        loss = self.nll(input_tokens, output_tokens,
                        current_accumulation_step, train_mode)
            

        assert loss.ndim == 2
        if self.ignore_bos:
            loss[:, 1:] = loss[:, 1:]
            valid_tokens[:, 1:] = valid_tokens[:, 1:]

        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens

        return Loss(loss=token_nll,
                    nlls=nlls,
                    prior_loss=0.0,
                    num_tokens=num_tokens)
