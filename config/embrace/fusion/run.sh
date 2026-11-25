#!/usr/bin/env bash

printf '%s\n' '此文件仅供复制命令，请选择一条在项目根目录执行；参数直接修改对应 YAML。'
return 0 2>/dev/null || exit 0

# Target: CBraMod
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/attention/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/bciciv2a/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/chb-mit/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/faced/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/hmc/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s1/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s3/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/mumtaz/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/physio/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/seedv/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/shu/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/speech/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/stress/t-cbramod_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/tuev/t-cbramod_s-labram-cbramod-codebrain

# Target: CodeBrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/attention/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/bciciv2a/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/chb-mit/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/faced/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/hmc/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s1/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s3/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/mumtaz/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/physio/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/seedv/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/shu/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/speech/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/stress/t-codebrain_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/tuev/t-codebrain_s-labram-cbramod-codebrain

# Target: LaBraM
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/attention/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/bciciv2a/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/chb-mit/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/faced/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/hmc/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s1/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/isruc-s3/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/mumtaz/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/physio/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/seedv/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/shu/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/speech/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/stress/t-labram_s-labram-cbramod-codebrain
CUDA_VISIBLE_DEVICES=0 uv run python -B -m methods.embrace.main --config-name embrace/fusion/tuev/t-labram_s-labram-cbramod-codebrain
