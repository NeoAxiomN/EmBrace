#!/usr/bin/env bash

printf '%s\n' '此文件仅供复制命令，请选择一条在项目根目录执行。'
return 0 2>/dev/null || exit 0

CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/attention
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/bciciv2a
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/chb-mit
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/faced
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/hmc
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/isruc-s1
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/isruc-s3
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/mumtaz
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/physio
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/seedv
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/shu
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/speech
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/stress
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.select --config-name embrace/select/tuev
