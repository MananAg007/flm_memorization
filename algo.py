import collections

import numpy as np
import torch
import torch.nn.functional as F
import trainer_base
import utils
import models


def stopgrad(x):
    """Stop gradient for x."""
    return x.detach()


class FLMBase(trainer_base.TrainerBase):
    """Base class for FLM/FMLM.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.t_min = config.algo.t_min
        self.t_max = config.algo.t_max
        self.lut_a2g, self.lut_g2a = utils.build_luts(K=self.vocab_size)
        self._is_resuming = (
            config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path is not None
            and utils.fsspec_exists(config.checkpointing.resume_ckpt_path)
        )

    def _validate_configuration(self):
        pass

    def training_step(self, batch, batch_idx):
        return super().training_step(batch, batch_idx)

    def _process_sigma(self, sigma):
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)
        assert sigma.ndim == 2
        sigma = sigma.mean(-1).squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not self.config.algo.time_conditioning:
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1, sigma.shape
        return sigma

    def _process_model_output(self, model_output, xt, sigma):
        """tanh logit softcap (cap=30) followed by log_softmax over vocab."""
        del xt, sigma
        cap = 30.0
        model_output = cap * torch.tanh(model_output / cap)
        return model_output.log_softmax(dim=-1)

    def _process_model_input(self, x0, valid_tokens):
        return x0, None, valid_tokens

    def _loss(self, x0, valid_tokens,
              current_accumulation_step=None,
              train_mode=False,
              xT=None, given_t=None, not_sampling_t=False):
        """Override to always dispatch to self.loss() for all FLM classes."""
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(x0, valid_tokens)
        loss = self.loss(input_tokens, output_tokens,
                         current_accumulation_step, train_mode,
                         xT=xT, given_t=given_t,
                         not_sampling_t=not_sampling_t)
        assert loss.ndim == 2
        if self.ignore_bos:
            loss[:, 1:] = loss[:, 1:]
            valid_tokens[:, 1:] = valid_tokens[:, 1:]

        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens
        return trainer_base.Loss(loss=token_nll,
                                 nlls=nlls,
                                 prior_loss=0.0,
                                 num_tokens=num_tokens)

    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        raise NotImplementedError

    def nll(self, input_tokens, output_tokens,
            current_accumulation_step=None, train_mode=False):
        raise NotImplementedError

    def _sample_t_interval(self, n, accum_step, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        if accum_step is not None:
            batch_dim = n
            n = self.config.loader.global_batch_size
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
            perm = torch.randperm(n, device=self.device)
            _eps_t = _eps_t[perm]
        t = (t_max - t_min) * _eps_t + t_min
        if accum_step is not None:
            t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t = t.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t = t.chunk(self.trainer.accumulate_grad_batches)[accum_step]
            t = t[:batch_dim]
        return t

    def _tau_to_t(self, tau):
        """Convert alpha-space time tau to gamma-space time t.

        When ``algo.skip_time_reparam`` is True (FLM+/FMLM+ today), the
        reparam is the identity. Otherwise applies the LUT
        ``utils.alpha_to_gamma``.
        """
        if getattr(self.config.algo, 'skip_time_reparam', False):
            return tau
        return utils.alpha_to_gamma(tau, self.lut_a2g)

    def _t_to_tau(self, t):
        """Inverse of :meth:`_tau_to_t`."""
        if getattr(self.config.algo, 'skip_time_reparam', False):
            return t
        return utils.gamma_to_alpha(t, self.lut_g2a)

    def corrupt_continuous(self, x0, t):
        """Corrupt data x0 at time t using linear interpolation with Gaussian noise."""
        t = t.unsqueeze(-1).unsqueeze(-1)
        target_data = F.one_hot(x0, self.vocab_size).float()
        noise = torch.randn_like(target_data, dtype=torch.float32)
        x_t = (1 - t) * noise + t * target_data
        return x_t, target_data

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)

    def on_load_checkpoint(self, checkpoint):
        print("Resuming training from checkpoint...")
        self._is_resuming = True
        if 'state_dict' in checkpoint:
            checkpoint['state_dict'] = self._filter_checkpoint_state_dict(
                checkpoint['state_dict'])
        if self.config.mode == 'sample_eval':
            if getattr(self.backbone, 'learnable_loss_weighting', None) is not None:
                if not any(k.startswith('backbone.learnable_loss_weighting')
                           for k in checkpoint['state_dict'].keys()):
                    print("Learnable_loss_weighting not found in checkpoint. "
                          "Initializing from scratch for eval mode.")
                    for name, param in self.backbone.learnable_loss_weighting.named_parameters():
                        param_key = f'backbone.learnable_loss_weighting.{name}'
                        checkpoint['state_dict'][param_key] = param.data.clone()
        super().on_load_checkpoint(checkpoint)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = collections.OrderedDict(
            (k, v) for k, v in checkpoint['state_dict'].items()
            if not k.startswith(('teacher', 'diag_teacher')))
        super().on_save_checkpoint(checkpoint)

    def _filter_checkpoint_state_dict(self, state_dict):
        """Filter teacher keys and strip _orig_mod from checkpoint state_dict."""
        new_state_dict = collections.OrderedDict()
        for k, v in state_dict.items():
            if k.startswith(('teacher', 'diag_teacher')):
                continue
            new_key = k.replace('._orig_mod.', '.')
            new_state_dict[new_key] = v
        return new_state_dict

    def forward_no_softmax(self, xt, tau, tau_prime=None, **kwargs):
        tau = self._process_sigma(tau)
        if tau_prime is not None:
            tau_prime = self._process_sigma(tau_prime)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
            model_output = self.backbone(xt, tau, tau_prime, **kwargs)
        return model_output

    def _extract_ema_state_dict(self, model, checkpoint):
        """Extract EMA parameters from checkpoint into a state_dict for model."""
        ema_state = checkpoint.get('ema', None)
        if not ema_state:
            print("Warning: No EMA found, using regular state_dict")
            return {k.replace('backbone.', '').replace('._orig_mod.', ''): v
                    for k, v in checkpoint['state_dict'].items()
                    if k.startswith('backbone.')}

        new_sd = collections.OrderedDict()
        shadow_params = ema_state['shadow_params']
        param_names = [n for n, p in model.named_parameters()
                       if p.requires_grad]
        print(f"EMA shadow_params: {len(shadow_params)}, "
              f"Model param_names: {len(param_names)}")
        min_len = min(len(shadow_params), len(param_names))
        for name, val in zip(param_names[:min_len],
                             shadow_params[:min_len]):
            new_sd[name] = val
        for k, v in checkpoint['state_dict'].items():
            clean_k = k.replace('backbone.', '').replace('._orig_mod.', '')
            if (clean_k not in new_sd
                    and clean_k in [n for n, _ in model.named_parameters()]):
                new_sd[clean_k] = v
                print(f"Loaded missing param from state_dict: {clean_k}")
        if len(shadow_params) != len(param_names):
            print(f"Warning: EMA param count mismatch. "
                  f"Loaded {min_len}/{len(param_names)} from EMA, "
                  f"rest from state_dict")
        return new_sd

    def _load_teacher_model(self, path, use_plain_config=True):
        """Load a frozen teacher model from checkpoint. ``use_plain_config``
        temporarily disables double_temb / learnable_loss_weighting to match
        a base model's EMA parameter shapes.
        """
        print(f"Loading teacher model from: {path}")
        if use_plain_config:
            saved = (self.config.algo.double_temb,
                     self.config.algo.learnable_loss_weighting)
            self.config.algo.double_temb = False
            self.config.algo.learnable_loss_weighting = False

        assert self.config.algo.backbone == 'dit', \
            "Only DIT backbone supported for teacher model"
        model = models.dit.DIT(self.config, vocab_size=self.vocab_size)

        if use_plain_config:
            (self.config.algo.double_temb,
             self.config.algo.learnable_loss_weighting) = saved

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state_dict = self._extract_ema_state_dict(model, checkpoint)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device).eval()
        for param in model.parameters():
            param.requires_grad = False
        return model

    def _copy_teacher_weights_to_student(self, teacher_dict):
        """Copy teacher weights to student backbone and zero-init sigma_map_prime."""
        with torch.no_grad():
            student_dict = self.backbone.state_dict()
            for name, param in teacher_dict.items():
                print(f"Copying parameter: {name}")
                if name in student_dict:
                    student_dict[name].copy_(param)
            if (hasattr(self.backbone, 'sigma_map_prime')
                    and self.backbone.sigma_map_prime is not None):
                for name, param in self.backbone.sigma_map_prime.named_parameters():
                    if 'mlp.2' in name:
                        param.zero_()
                        print(f"Zero initialized student sigma_map_prime: {name}")

    @staticmethod
    def _zero_init_module(module):
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data.zero_()
                if m.bias is not None:
                    m.bias.data.zero_()

    @staticmethod
    def _random_init_module(module, std=0.02):
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data.normal_(mean=0.0, std=std)
                if m.bias is not None:
                    m.bias.data.zero_()


class FLM(FLMBase):
    """Flow Language Model: continuous (Gaussian -> one-hot) flow matching over
    the simplex, sampled with an Euler ODE solver. Ported unchanged from the
    original FLM codebase (github.com/david3684/flm).
    """

    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        del given_t, not_sampling_t, output_tokens
        B = x0.shape[0]
        tau_t = self._sample_t_interval(B, current_accumulation_step,
                                        t_min=self.t_min, t_max=self.t_max)
        t = self._tau_to_t(tau_t)
        x_t, target_data = self.corrupt_continuous(x0, t)
        f = self.forward(x_t, tau_t)  # condition on tau_t
        loss = -(target_data * f).sum(dim=-1)
        self.log('loss', loss.mean(), prog_bar=True)
        if self.config.algo.learnable_loss_weighting is True:
            loss_weight = self.backbone.learnable_loss_weighting(tau_t)
            loss_weight = loss_weight.unsqueeze(-1)
            loss = torch.exp(-loss_weight) * loss + loss_weight
            self.log('loss_weighted', loss.mean(), prog_bar=True)
        return loss

    def _initial_noise(self, num_samples, L, V):
        return torch.randn((num_samples, L, V), device=self.device,
                           dtype=self.dtype)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5):
        """Generate samples using Euler ODE solver."""
        if num_steps is None:
            num_steps = self.config.sampling.steps
        B = num_samples
        V = self.vocab_size
        L = self.num_tokens
        device = self.device

        tau_vals = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        z = self._initial_noise(num_samples, L, V)

        for i in range(num_steps):
            tau_t_curr = tau_vals[i]
            tau_t_next = tau_vals[i + 1]
            tau_t_in = tau_t_curr.expand(B)
            t_in = self._tau_to_t(tau_t_in)
            dt = self._tau_to_t(tau_t_next.expand(B)) - t_in
            x_1_pred = self.forward(z, tau_t_in)
            x_1_pred_probs = x_1_pred.exp()

            if i == num_steps - 1:
                z = x_1_pred_probs
                break

            v = (x_1_pred_probs - z) / (1.0 - t_in.view(-1, 1, 1) + 1e-5)
            z = z + dt.view(-1, 1, 1) * v

        return z.argmax(dim=-1)


class FLMCF(FLM):
    """FLM regressed onto the exact closed-form denoiser instead of the
    single-sample one-hot.

    Identical interpolant, backbone, loss family and Euler sampler as
    :class:`FLM`. The only change is the regression target: where FLM uses the
    one-hot ``x_1`` that happened to generate ``x_t``, this uses

        D*_t(x_t) = sum_i lambda_i x^(i),
        lambda_i  = softmax_i( t / (1-t)^2 * <x_t, x^(i)> ),

    the posterior-weighted mean over *all* D training rows. Since
    ``E[x_1 | x_t] = D*_t(x_t)`` the two losses share a minimiser and differ
    only in gradient variance, so this isolates target stochasticity as an
    explanation for generalisation.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        # Bounds the (B, L, chunk) gather/scatter intermediates over the D pool.
        self.cf_chunk_size = int(getattr(config.algo, 'cf_chunk_size', 4096))
        self._cf_pool = None    # (L, D) token ids, lazily loaded onto device

    def _load_cf_pool(self):
        """The D training rows, transposed to (L, D). Must be exactly the rows
        the loader trains on -- scoring against the master pool instead would
        silently change the target distribution."""
        import dataloader
        d = self.config.data
        if self.is_permutation:
            rows = dataloader.permutation_train_set(d)
        elif self.is_dyck:
            rows = dataloader.dyck_train_set(d)
        elif self.is_palindrome:
            rows = dataloader.palindrome_train_set(d)
        else:
            raise ValueError(
                'FLMCF needs an enumerable training pool; got '
                f'data.tokenizer_name_or_path='
                f'{getattr(d, "tokenizer_name_or_path", None)!r}.')
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        self._cf_pool = torch.from_numpy(rows).to(self.device).t().contiguous()
        print(f'[FLMCF] closed-form pool: D={rows.shape[0]}, L={rows.shape[1]}')

    @torch.no_grad()
    def closed_form_denoiser(self, x_t, t):
        """Exact denoiser ``D*_t(x_t)``, shape (B, L, V), as a per-position
        distribution. Chunked over the D candidates."""
        if self._cf_pool is None:
            self._load_cf_pool()
        cand = self._cf_pool                                  # (L, D)
        L, M = cand.shape
        x = x_t.float()
        B, V = x.shape[0], x.shape[-1]
        assert x.shape[1] == L, f'x_t length {x.shape[1]} != pool length {L}'

        # p_j = <x_t, x^(j)> = sum_l x_t[b, l, cand[l, j]].
        p = torch.empty(B, M, device=x.device, dtype=x.dtype)
        for m0 in range(0, M, self.cf_chunk_size):
            c = cand[:, m0:m0 + self.cf_chunk_size]
            idx = c.unsqueeze(0).expand(B, -1, -1)            # (B, L, mc)
            p[:, m0:m0 + c.shape[1]] = torch.gather(x, 2, idx).sum(dim=1)

        alpha = (t / ((1.0 - t) ** 2 + 1e-8)).view(B, 1)
        lam = torch.softmax(alpha * p, dim=1)                 # (B, D)

        D = torch.zeros(B, L, V, device=x.device, dtype=x.dtype)
        for m0 in range(0, M, self.cf_chunk_size):
            c = cand[:, m0:m0 + self.cf_chunk_size]
            idx = c.unsqueeze(0).expand(B, -1, -1)
            src = lam[:, m0:m0 + c.shape[1]].unsqueeze(1).expand(B, L, -1)
            D.scatter_add_(2, idx, src)
        return D

    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        del given_t, not_sampling_t, output_tokens
        B = x0.shape[0]
        tau_t = self._sample_t_interval(B, current_accumulation_step,
                                        t_min=self.t_min, t_max=self.t_max)
        t = self._tau_to_t(tau_t)
        x_t, _ = self.corrupt_continuous(x0, t)
        target_data = self.closed_form_denoiser(x_t, t)
        f = self.forward(x_t, tau_t)
        loss = -(target_data * f).sum(dim=-1)
        self.log('loss', loss.mean(), prog_bar=True)
        if self.config.algo.learnable_loss_weighting is True:
            loss_weight = self.backbone.learnable_loss_weighting(tau_t)
            loss_weight = loss_weight.unsqueeze(-1)
            loss = torch.exp(-loss_weight) * loss + loss_weight
            self.log('loss_weighted', loss.mean(), prog_bar=True)
        return loss


class FMLMCF(FLMBase):
    """Flow *map* regressed directly onto the integrated closed-form ODE.

    Where :class:`FLMCF` supervises the instantaneous denoiser ``D*_t`` at a
    sampled ``t``, this supervises the endpoint of the closed-form
    probability-flow ODE,

        delta*_{0,1}(x_0) = x_0 + int_0^1 (D*_t(x_t) - x_t) / (1 - t) dt,

    which for distinct equal-norm one-hot rows collapses to the single training
    row the noise flows to. So the network is a one-step operator: one forward
    pass at a constant time carries ``x_0`` to that row, the target is a
    deterministic retrieval rather than a stochastic draw, and sampling costs
    1 NFE. Fitting it exactly is memorisation by construction -- which is the
    point of the arm.

    The integration never materialises the (B, L, V) state. ``D*_t`` depends on
    it only through the scores ``p_j = <x_t, x^(j)>``, and the ODE is linear, so
    ``dp_j/dt = (<D*_t, x^(j)> - p_j) / (1 - t)`` is an exact closed recursion
    on the (B, D) score matrix alone.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        # Bounds the (B, L, chunk) gather/scatter intermediates over the D pool.
        self.cf_chunk_size = int(getattr(config.algo, 'cf_chunk_size', 4096))
        # Euler grid for the target ODE. t_end < 1 keeps 1/(1-t) finite; by then
        # the posterior is effectively one-hot on a single pool row.
        self.cf_num_steps = int(getattr(config.algo, 'cf_num_steps', 8))
        self.cf_t_end = float(getattr(config.algo, 'cf_t_end', 0.999))
        self._cf_pool = None    # (L, D) token ids, lazily loaded onto device

    def _load_cf_pool(self):
        """The D training rows, transposed to (L, D). Must be exactly the rows
        the loader trains on -- integrating against the master pool instead
        would silently change the target."""
        import dataloader
        d = self.config.data
        if self.is_permutation:
            rows = dataloader.permutation_train_set(d)
        elif self.is_dyck:
            rows = dataloader.dyck_train_set(d)
        elif self.is_palindrome:
            rows = dataloader.palindrome_train_set(d)
        else:
            raise ValueError(
                'FMLMCF needs an enumerable training pool; got '
                f'data.tokenizer_name_or_path='
                f'{getattr(d, "tokenizer_name_or_path", None)!r}.')
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        self._cf_pool = torch.from_numpy(rows).to(self.device).t().contiguous()
        print(f'[FMLMCF] closed-form pool: D={rows.shape[0]}, L={rows.shape[1]}')

    def _cf_scores(self, x):
        """``p_j = <x, x^(j)>`` against every pool row, shape (B, D)."""
        if self._cf_pool is None:
            self._load_cf_pool()
        cand = self._cf_pool                                  # (L, D)
        L, M = cand.shape
        B = x.shape[0]
        assert x.shape[1] == L, f'x length {x.shape[1]} != pool length {L}'
        p = torch.empty(B, M, device=x.device, dtype=x.dtype)
        for m0 in range(0, M, self.cf_chunk_size):
            c = cand[:, m0:m0 + self.cf_chunk_size]
            idx = c.unsqueeze(0).expand(B, -1, -1)            # (B, L, mc)
            p[:, m0:m0 + c.shape[1]] = torch.gather(x, 2, idx).sum(dim=1)
        return p

    def _cf_mix(self, lam):
        """``sum_j lam_j x^(j)`` as a per-position distribution, (B, L, V)."""
        cand = self._cf_pool                                  # (L, D)
        L, M = cand.shape
        B = lam.shape[0]
        out = torch.zeros(B, L, self.vocab_size,
                          device=lam.device, dtype=lam.dtype)
        for m0 in range(0, M, self.cf_chunk_size):
            c = cand[:, m0:m0 + self.cf_chunk_size]
            idx = c.unsqueeze(0).expand(B, -1, -1)
            src = lam[:, m0:m0 + c.shape[1]].unsqueeze(1).expand(B, L, -1)
            out.scatter_add_(2, idx, src)
        return out

    @torch.no_grad()
    def closed_form_delta01(self, noise):
        """Integrate to ``cf_t_end`` and return the per-position argmax of the
        endpoint, shape (B, L)."""
        return self._cf_mix(self._cf_endpoint_posterior(noise)).argmax(dim=-1)

    @torch.no_grad()
    def _cf_endpoint_posterior(self, noise):
        """Posterior over the D training rows at ``cf_t_end``, shape (B, D)."""
        p = self._cf_scores(noise.float())
        ts = torch.linspace(0.0, self.cf_t_end, self.cf_num_steps + 1,
                            device=p.device, dtype=p.dtype)

        def posterior(t):
            alpha = t / ((1.0 - t) ** 2 + 1e-8)
            return torch.softmax(alpha * p, dim=1)

        for k in range(self.cf_num_steps):
            t, dt = ts[k], ts[k + 1] - ts[k]
            dD = self._cf_scores(self._cf_mix(posterior(t)))
            p = p + (dt / (1.0 - t + 1e-8)) * (dD - p)
        return posterior(ts[-1])

    def _one_step_forward(self, x_in):
        """Backbone at a single constant time -- the map is not time-indexed."""
        sigma = torch.zeros(x_in.shape[0], device=x_in.device,
                            dtype=torch.float32)
        return self.forward(x_in, sigma)

    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        del output_tokens, current_accumulation_step, train_mode
        del xT, given_t, not_sampling_t
        # The batch only sets B: the target is produced by the ODE from fresh
        # noise, not read off this row. Every pool row stays reachable, weighted
        # by the measure of its basin under N(0, I).
        B = x0.shape[0]
        noise = torch.randn(B, self.num_tokens, self.vocab_size,
                            device=self.device, dtype=torch.float32)
        target = self.closed_form_delta01(noise)              # (B, L)
        log_p = self._one_step_forward(noise)                 # (B, L, V)
        loss = -torch.gather(log_p, 2, target.unsqueeze(-1)).squeeze(-1)
        self.log('loss', loss.mean(), prog_bar=True)
        return loss

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5):
        """Noise -> argmax in a single forward pass."""
        del num_steps, eps
        noise = torch.randn(num_samples, self.num_tokens, self.vocab_size,
                            device=self.device, dtype=torch.float32)
        return self._one_step_forward(noise).argmax(dim=-1)


class MDLM(trainer_base.TrainerBase):
    """Masked Diffusion Language Model (absorbing-state discrete diffusion). Implements
    absorbing-state corruption (``q_xt``), SUBS parameterization, ELBO
    weighting, and a prompt-conditioned ancestral sampler.
    """

    def __init__(self, config, tokenizer):
        vocab_size = len(tokenizer)
        if (not hasattr(tokenizer, 'mask_token')
                or tokenizer.mask_token is None):
            self.mask_index = vocab_size
            vocab_size += 1
        else:
            self.mask_index = tokenizer.mask_token_id
        super().__init__(config, tokenizer, vocab_size=vocab_size)
        self.diffusion_type = 'absorbing'
        self.post_process_mode = getattr(
            config.algo, 'post_process_mode', 'log_probs')
        assert self.parameterization == 'subs', (
            'MDLM expects algo.parameterization=subs, got '
            f'{self.parameterization!r}')
        assert self.post_process_mode in ('log_probs', 'logits'), \
            self.post_process_mode

    # -- corruption / parameterization ------------------------------------
    def prior_sample(self, *batch_dims):
        return self.mask_index * torch.ones(
            *batch_dims, dtype=torch.int64, device=self.device)

    def _sigma_from_alphat(self, alpha_t):
        return -torch.log(alpha_t)

    def _process_sigma(self, sigma):
        if sigma is None:
            return sigma
        if sigma.ndim > 1:
            sigma = sigma.reshape(sigma.shape[0], -1).mean(-1)
        sigma = sigma.squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        return sigma

    def q_xt(self, x, alpha_t, valid_tokens=None):
        """Absorbing forward process: each token is replaced by ``mask_index``
        with probability ``1 - alpha_t``. Positions with ``valid_tokens == 0``
        (e.g. the prompt) are kept clean so the model conditions on them."""
        move_indices = torch.rand(*x.shape, device=x.device) < (1 - alpha_t)
        xt = torch.where(move_indices, self.mask_index, x)
        if valid_tokens is not None:
            xt = torch.where(valid_tokens.bool(), xt, x)
        return xt

    def _subs_parameterization(self, model_output, xt):
        # SUBS: forbid predicting the mask token, renormalize to log-probs, and
        # carry already-revealed tokens over deterministically.
        model_output[:, :, self.mask_index] += self.neg_infinity
        model_output = model_output - torch.logsumexp(
            model_output, dim=-1, keepdim=True)
        unmasked = (xt != self.mask_index)
        model_output[unmasked] = self.neg_infinity
        model_output[unmasked, xt[unmasked]] = 0
        return model_output

    def _process_model_output(self, model_output, xt, sigma):
        del sigma
        if self.post_process_mode == 'logits':
            model_output[..., self.mask_index] = self.neg_infinity
            unmasked = (xt != self.mask_index)[..., None]
            deterministic = model_output.new_full(
                model_output.shape, self.neg_infinity)
            deterministic.scatter_(-1, xt.unsqueeze(-1), 0.0)
            return torch.where(unmasked, deterministic, model_output)
        return self._subs_parameterization(model_output, xt)

    def _process_model_input(self, x0, valid_tokens):
        return x0, None, valid_tokens

    # -- training / eval loss ---------------------------------------------
    def _sample_t(self, n, accum_step=None):
        del accum_step
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
        return (1 - self.sampling_eps) * _eps_t + self.sampling_eps

    def nll_per_token(self, log_x_theta, x0, alpha_t, dalpha_t):
        log_p_theta = torch.gather(
            log_x_theta, -1, x0[:, :, None]).squeeze(-1)
        if getattr(self, 'loss_type', 'elbo') == 'low_var':
            coeff = -1.0
        else:
            coeff = dalpha_t / (1 - alpha_t)
        return coeff * log_p_theta

    def nll(self, x0, output_tokens, valid_tokens=None,
            current_accumulation_step=None, train_mode=False):
        del output_tokens, train_mode
        if self.post_process_mode == 'logits':
            raise ValueError(
                'post_process_mode=logits is sampling-only; use log_probs '
                'for training/eval.')
        t = self._sample_t(x0.shape[0], current_accumulation_step)
        dalpha_t, alpha_t = self.noise(t)
        alpha_t = alpha_t.unsqueeze(-1)
        dalpha_t = dalpha_t.unsqueeze(-1)
        sigma = self._sigma_from_alphat(alpha_t)
        xt = self.q_xt(x0, alpha_t, valid_tokens=valid_tokens)
        log_x_theta = self.forward(xt, sigma)
        return self.nll_per_token(log_x_theta, x0, alpha_t, dalpha_t)

    def _loss(self, x0, valid_tokens, current_accumulation_step=None,
              train_mode=False, **kwargs):
        del kwargs
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(x0, valid_tokens)
        loss = self.nll(input_tokens, output_tokens, valid_tokens,
                        current_accumulation_step, train_mode)
        assert loss.ndim == 2
        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens.clamp(min=1)
        return trainer_base.Loss(loss=token_nll, nlls=nlls,
                                 prior_loss=0.0, num_tokens=num_tokens)

    # -- sampling ---------------------------------------------------------
    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5,
                         x0=None, prompt_mask=None,
                         prompt_tokens=None, prompt_lens=None, **kwargs):
        """Prompt-conditioned ancestral sampling. Accepts either
            * prompt_tokens + prompt_lens, or
            * x0 + prompt_mask, or
            * neither (unconditional),
        and returns a ``(B, L)`` LongTensor of token ids. ``num_steps`` is the
        number of ancestral denoising steps."""
        kwargs.pop('keep_k', None)
        kwargs.pop('rounds', None)
        temperature = kwargs.pop('temperature', None)
        if temperature is None:
            temperature = self.config.sampling.get('temperature', 1.0)
        temperature = float(temperature)
        if kwargs:
            print('[MDLM.generate_samples] ignoring kwargs: '
                  f'{list(kwargs.keys())}')

        if num_steps is None:
            steps_cfg = self.config.sampling.steps
            try:
                num_steps = int(steps_cfg)
            except (TypeError, ValueError):
                num_steps = int(list(steps_cfg)[0])
        num_steps = int(num_steps)

        if prompt_tokens is not None:
            if isinstance(prompt_tokens, np.ndarray):
                prompt_tokens = torch.from_numpy(prompt_tokens)
            x0 = prompt_tokens.to(self.device, dtype=torch.long)
            B, L = x0.shape
            if prompt_lens is None:
                raise ValueError(
                    'prompt_lens is required when prompt_tokens is provided.')
            if isinstance(prompt_lens, np.ndarray):
                prompt_lens = torch.from_numpy(prompt_lens)
            prompt_lens = prompt_lens.to(self.device, dtype=torch.long)
            positions = torch.arange(L, device=self.device).unsqueeze(0)
            prompt_mask = positions < prompt_lens.unsqueeze(1)
        elif x0 is not None and prompt_mask is not None:
            x0 = x0.to(self.device, dtype=torch.long)
            prompt_mask = prompt_mask.to(self.device).bool()
            B, L = x0.shape
        else:
            B, L = int(num_samples), self.num_tokens
            x0, prompt_mask = None, None

        sampler = getattr(self, 'sampler', 'ancestral') or 'ancestral'
        if sampler == 'confidence':
            return self._confidence_sample(
                B, L, x0, prompt_mask, num_steps, eps, temperature)
        if sampler == 'uniform':
            return self._uniform_sample(
                B, L, x0, prompt_mask, num_steps, eps, temperature)
        return self._ancestral_sample(
            B, L, x0, prompt_mask, num_steps, eps, temperature)

    @torch.no_grad()
    def _ancestral_sample(self, B, L, x0, prompt_mask, num_steps, eps,
                          temperature):
        device = self.device
        xt = self.prior_sample(B, L)
        if prompt_mask is not None:
            xt = torch.where(prompt_mask, x0, xt)
        timesteps = torch.linspace(1, eps, num_steps + 1, device=device)
        ones = torch.ones(B, 1, device=device)
        for i in range(num_steps):
            is_last = (i == num_steps - 1)
            _, alpha_t = self.noise(timesteps[i] * ones)
            if alpha_t.ndim == 1:
                alpha_t = alpha_t.unsqueeze(-1)
            if is_last:
                alpha_s = torch.ones_like(alpha_t)
            else:
                _, alpha_s = self.noise(timesteps[i + 1] * ones)
                if alpha_s.ndim == 1:
                    alpha_s = alpha_s.unsqueeze(-1)
            sigma_t = self._sigma_from_alphat(alpha_t)
            log_probs = self.forward(xt, sigma_t)
            x0_sample = trainer_base.sample_categorical(
                log_probs.exp(), temperature=temperature)
            if is_last:
                should_denoise = torch.ones_like(xt, dtype=torch.bool)
            else:
                denoise_prob = (alpha_s - alpha_t) / (1 - alpha_t)
                should_denoise = torch.rand(B, L, device=device) < denoise_prob
            is_masked = (xt == self.mask_index)
            xt = torch.where(is_masked & should_denoise, x0_sample, xt)
            if prompt_mask is not None:
                xt = torch.where(prompt_mask, x0, xt)
        return xt

    @torch.no_grad()
    def _confidence_sample(self, B, L, x0, prompt_mask, num_steps, eps,
                           temperature):
        """MaskGIT-style confidence-based parallel decoding for MDLM: from the
        all-mask prior, each step commits the most confident still-masked
        positions (``ceil(remaining_masks / remaining_steps)`` per step) with
        no remasking. ``temperature=0`` recovers argmax.
        """
        x = self.prior_sample(B, L)
        if prompt_mask is not None:
            x = torch.where(prompt_mask, x0, x)
        for step in range(num_steps):
            is_mask = (x == self.mask_index)
            num_masked = is_mask.sum(dim=-1)
            if int(num_masked.max()) == 0:
                break
            remaining_steps = num_steps - step
            k = torch.ceil(
                num_masked.float() / remaining_steps).long().clamp(min=1)

            frac_masked = is_mask.float().mean(dim=-1, keepdim=True)
            t = frac_masked.clamp(min=eps, max=1.0 - eps)
            _, alpha_t = self.noise(t)
            sigma = self._sigma_from_alphat(alpha_t)

            log_p = self.forward(x, sigma)
            conf, argmax = log_p.max(dim=-1)
            if temperature == 0.0:
                pred = argmax
            else:
                pred = trainer_base.sample_categorical(
                    log_p.exp(), temperature)
            conf = conf.masked_fill(~is_mask, float('-inf'))

            ranks = torch.argsort(
                torch.argsort(conf, dim=-1, descending=True), dim=-1)
            commit = (ranks < k.unsqueeze(1)) & is_mask
            x = torch.where(commit, pred, x)

        if prompt_mask is not None:
            x = torch.where(prompt_mask, x0, x)
        return x

    @torch.no_grad()
    def _uniform_sample(self, B, L, x0, prompt_mask, num_steps, eps,
                        temperature):
        """Fixed-schedule ancestral sampling: every step commits exactly
        ``ceil(remaining_masks / remaining_steps)`` still-masked positions,
        chosen UNIFORMLY AT RANDOM, with no remasking.

        The ancestral sampler draws its commit set from the noise schedule, so
        the number committed per step is random -- at ``S >> L`` most steps
        commit nothing and a few commit two at once, and those simultaneous
        commits are sampled independently from a marginal the model can only
        factorize (OB2). Here the schedule is deterministic instead: at
        ``num_steps >= L`` exactly one position moves per step, which removes
        the coupling break entirely and costs exactly ``L`` NFE.

        Positions are picked at random rather than by confidence so this stays
        a plain ancestral sampler with a fixed budget -- ``_confidence_sample``
        is the MaskGIT-style variant that additionally reorders decoding.
        """
        x = self.prior_sample(B, L)
        if prompt_mask is not None:
            x = torch.where(prompt_mask, x0, x)
        for step in range(num_steps):
            is_mask = (x == self.mask_index)
            num_masked = is_mask.sum(dim=-1)
            if int(num_masked.max()) == 0:
                break
            remaining_steps = num_steps - step
            k = torch.ceil(
                num_masked.float() / remaining_steps).long().clamp(min=1)

            frac_masked = is_mask.float().mean(dim=-1, keepdim=True)
            t = frac_masked.clamp(min=eps, max=1.0 - eps)
            _, alpha_t = self.noise(t)
            sigma = self._sigma_from_alphat(alpha_t)

            log_p = self.forward(x, sigma)
            if temperature == 0.0:
                pred = log_p.argmax(dim=-1)
            else:
                pred = trainer_base.sample_categorical(
                    log_p.exp(), temperature)

            # Random priority over the masked positions; take the top k.
            score = torch.rand(B, L, device=x.device).masked_fill(
                ~is_mask, -1.0)
            ranks = torch.argsort(
                torch.argsort(score, dim=-1, descending=True), dim=-1)
            commit = (ranks < k.unsqueeze(1)) & is_mask
            x = torch.where(commit, pred, x)

        if prompt_mask is not None:
            x = torch.where(prompt_mask, x0, x)
        return x

    # -- checkpoint loading ----------------------------------------------
    def load_state_dict(self, state_dict, strict=True):
        if any('._orig_mod.' in k for k in state_dict):
            state_dict = {k.replace('._orig_mod.', '.'): v
                          for k, v in state_dict.items()}
        own = set(self.state_dict().keys())
        dropped = [k for k in state_dict if k not in own]
        if dropped:
            print(f'[MDLM] dropping {len(dropped)} checkpoint key(s) absent '
                  f'from the model (e.g. {dropped[:3]})')
            state_dict = {k: v for k, v in state_dict.items() if k in own}
        return super().load_state_dict(state_dict, strict=False)



class AR(trainer_base.TrainerBase):
    """Autoregressive baseline (ported from the FLM repo's ``AR``).

    The permutation task is headless, so the start token is added here rather
    than assumed in the data: it is appended to the vocabulary and prepended
    input-side only. All ``N`` data positions stay supervised and sampling
    takes exactly ``N`` steps, so ``S`` is not a free axis for this arm.
    """

    def __init__(self, config, tokenizer):
        vocab_size = len(tokenizer)
        self.bos_index = vocab_size          # input-side start token
        super().__init__(config, tokenizer, vocab_size=vocab_size + 1)
        self._validate_configuration()

    def _validate_configuration(self):
        super()._validate_configuration()
        assert self.parameterization == 'ar', (
            f'AR expects algo.parameterization=ar, got {self.parameterization!r}')
        assert self.config.algo.causal_attention, (
            'AR needs algo.causal_attention=True (causal DiT blocks).')

    def _process_sigma(self, sigma):
        del sigma
        return None

    def _process_model_input(self, x0, valid_tokens):
        # Shift right: position i predicts x0[i] from x0[<i], BOS at i=0.
        bos = torch.full_like(x0[:, :1], self.bos_index)
        return torch.cat([bos, x0[:, :-1]], dim=1), x0, valid_tokens

    def _process_model_output(self, model_output, xt, sigma):
        del xt, sigma
        model_output[..., self.bos_index] = self.neg_infinity
        return model_output.log_softmax(-1)

    def nll(self, input_tokens, output_tokens,
            current_accumulation_step=None, train_mode=False):
        del current_accumulation_step
        p = float(getattr(self.config.algo, 'token_dropout', 0.0))
        if train_mode and p > 0:
            input_tokens = self._token_dropout(input_tokens, p)
        log_p = self.forward(input_tokens, None)
        return -log_p.gather(-1, output_tokens[:, :, None])[:, :, 0]

    def _token_dropout(self, tokens, p):
        """Zero the embedding of a random subset of context tokens (Gao et al.
        2025). Dropped rows become all-zero one-hots, which the embedding
        layer maps to the zero vector. BOS at position 0 is never dropped and
        there is no 1/(1-p) rescale, as in the paper. Targets are unchanged."""
        b, n = tokens.shape
        if self.config.algo.token_dropout_schedule == 'uniform':
            rate = torch.rand(b, 1, device=tokens.device) * p
        else:
            rate = torch.full((b, 1), p, device=tokens.device)
        keep = torch.rand(b, n, device=tokens.device) >= rate
        keep[:, 0] = True
        onehot = F.one_hot(tokens, self.vocab_size).to(torch.float32)
        return onehot * keep[..., None]

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5, **kwargs):
        """Left-to-right Gumbel-argmax sampling. ``num_steps`` is ignored: an
        AR pass is always one step per position. The input buffer is kept at
        full length so every forward matches the training shape -- causal
        attention makes the not-yet-written tail irrelevant."""
        del num_steps, eps, kwargs
        n = self.num_tokens
        xin = torch.full((num_samples, n), self.bos_index,
                         dtype=torch.long, device=self.device)
        out = torch.zeros_like(xin)
        noise = torch.distributions.Gumbel(0, 1).sample(
            (num_samples, n, self.vocab_size)).to(self.device)
        if self.config.sampling.use_float64:
            noise = noise.to(torch.float64)
        for i in range(n):
            log_p = self.forward(xin, None)[:, i, :]
            y = (log_p.to(noise.dtype) + noise[:, i, :]).argmax(-1)
            out[:, i] = y
            if i + 1 < n:
                xin[:, i + 1] = y
        return out
