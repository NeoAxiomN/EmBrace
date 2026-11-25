#!/usr/bin/env bash

printf '%s\n' '此文件仅供复制命令，请选择一条在项目根目录执行；参数直接修改对应 YAML。'
return 0 2>/dev/null || exit 0

# CBraMod
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/cbramod/tuev

# CodeBrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/codebrain/tuev

# CSBrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/csbrain/tuev

# LaBraM
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.finetune.main --config-name finetune/labram/tuev
