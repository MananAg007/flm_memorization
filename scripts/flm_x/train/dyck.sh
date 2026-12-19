#!/bin/bash
# FLM-X* (one-step flow map regressed on the exact flow ODE endpoint) on Dyck-K words.

DATA_DIR="/path/to/datasets/dyck"                   # pools from scripts/build_dataset.py
SAVE_DIR="/path/to/checkpoints/flm_x/dyck"          # checkpoint output directory
D=100000                                            # training-set size; Table 4 sweeps |D| = 1e2..1e5

python -u -m main \
  mode=train \
  loader.global_batch_size=1024 \
  loader.batch_size=1024 \
  loader.eval_batch_size=256 \
  loader.num_workers=0 \
  data=dyck \
  data.cache_dir=${DATA_DIR} \
  data.dyck_length=10 \
  data.dyck_k=8 \
  data.dyck_d=${D} \
  data.dyck_pool_size=100000 \
  data.data_seed=42 \
  model=mini \
  model.length=10 \
  model.n_blocks=8 \
  model.hidden_size=512 \
  +model.use_pos_emb=True \
  algo=flm_x \
  algo.cf_chunk_size=4096 \
  algo.cf_num_steps=8 \
  training.antithetic_sampling=True \
  sampling.steps=1 \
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
  wandb.name=flm_x_dyck_D${D} \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=10000 \
  callbacks.checkpoint_every_n_steps.save_top_k=1 \
  callbacks.checkpoint_every_n_steps.save_last=link \
  checkpointing.resume_from_ckpt=True \
  checkpointing.save_dir=${SAVE_DIR}/D${D}
