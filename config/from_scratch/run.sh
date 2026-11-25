#!/usr/bin/env bash

printf '%s\n' '此文件仅供复制命令，请选择一条在项目根目录执行；参数直接修改对应 YAML。'
return 0 2>/dev/null || exit 0

# CBraMod
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/cbramod/tuev

# CodeBrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/codebrain/tuev

# CSBrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/csbrain/tuev

# LaBraM
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name from_scratch/labram/tuev
