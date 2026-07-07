#!/bin/bash
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$LD_LIBRARY_PATH

save_root=${1:-'./runtime/results'}
task_name=${2:-"insert_screw_into_the_hole"}
PORT=${PORT:-8000}

PYTHONWARNINGS=ignore::UserWarning \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m evaluation.zerith.websocket_client_policy \
    --host 127.0.0.1 \
    --save_root ${save_root} \
    --task_name ${task_name} \
    --test_num 10 \
    --port ${PORT}