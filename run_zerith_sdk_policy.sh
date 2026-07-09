#!/bin/bash
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$LD_LIBRARY_PATH

save_root=${1:-'./runtime/results'}
task_name=${2:-"insert_screw_into_the_hole"}
PORT=${PORT:-8000}

sudo /home/robot/miniconda3/envs/lingbot-va/bin/python zerith_sdk_policy.py \
    --host 10.42.0.1 \
    --save_root ${save_root} \
    --task_name ${task_name} \
    --hdf_path assets/hdf5/episode.hdf5 \
    --init_frame_idx 1 \
    --post_init_sleep 5.0 \
    --num_iterations 10 \
    --fps 30 \
    --port ${PORT}