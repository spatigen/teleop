#!/usr/bin/bash

ROOT=$1
TASK=$2
MAX_EPISODE=$3
INTERP=$4

if [[ -z $ROOT ]]; then
    ROOT=/mnt/som
fi
if [[ -z $TASK ]]; then
    TASK=passover-0426
fi

for i in {0..$MAX_EPISODE}; do
    if [[ -z $TASK ]]; then
        python -m script.match --root $ROOT --task $TASK --otype align_v0 --episode_idx $i
    else
        python -m script.match --root $ROOT --task $TASK --otype align_v0 --episode_idx $i --interp 1
    fi
done
