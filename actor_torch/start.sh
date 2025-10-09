#!/bin/bash
# 以脚本所在目录为工作目录，使用相对路径与系统 Python
cd "$(dirname "$0")" || exit 1

nohup ./danserver 100000 >/dev/null 2>&1 &
sleep 0.5s
nohup python -u ./actor.py > ./actor_out.log 2>&1 &
sleep 0.5s
nohup python -u ./game.py > ./game_out.log 2>&1 &
sleep 0.5s
nohup python -u ./restart.py > ./restart_out.log 2>&1 &
