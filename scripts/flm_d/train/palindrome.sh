#!/bin/bash
# FLM-D (flow matching on the exact denoiser of the training set) on palindromes.

DATA_DIR="/path/to/datasets/palindrome"             # pools from scripts/build_dataset.py
SAVE_DIR="/path/to/checkpoints/flm_d/palindrome"    # checkpoint output directory
D=100000                                            # training-set size; Table 4 sweeps |D| = 1e2..1e5

python -u -m main \
  mode=train \
  loader.global_batch_size=1024 \
  loader.batch_size=1024 \
  loader.eval_batch_size=256 \
  loader.num_workers=0 \
  data=palindrome \
  data.cache_dir=${DATA_DIR} \
  data.palindrome_length=10 \
  data.palindrome_v=16 \
  data.palindrome_d=${D} \
  data.palindrome_pool_size=100000 \
  data.data_seed=42 \
  model=mini \
  model.length=10 \
  model.n_blocks=8 \
  model.hidden_size=512 \
  +model.use_pos_emb=True \
  algo=flm_d \
  algo.cf_chunk_size=4096 \
  training.antithetic_sampling=True \
  sampling.steps=128 \
  strategy.find_unused_parameters=false \
  sampling.num_sample_batches=4 \
  trainer.devices=1 \
  trainer.max_steps=100000 \
  trainer.precision=bf16 \
  trainer.val_check_interval=10000 \
  trainer.limit_val_batches=1 \
  trainer.num_sanity_val_steps=0 \
  +trainer.check_val_every_n_epoch=null \
  optim.lr=3e-4 \
  eval.compute_perplexity_on_sanity=False \
  eval.generate_samples=True \
  wandb.project=flm_memorization \
  wandb.name=flm_d_palindrome_D${D} \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=10000 \
  callbacks.checkpoint_every_n_steps.save_top_k=1 \
  callbacks.checkpoint_every_n_steps.save_last=link \
  checkpointing.resume_from_ckpt=True \
  checkpointing.save_dir=${SAVE_DIR}/D${D}
