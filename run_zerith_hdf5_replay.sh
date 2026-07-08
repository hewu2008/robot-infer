#!/bin/bash

sudo /home/robot/miniconda3/envs/lingbot-va/bin/python zerith_hdf5_replay.py \
    --hdf_path assets/hdf5/episode.hdf5 \
    --init_frame_idx 10 \
    --post_init_sleep 3.0