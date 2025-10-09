#!/bin/bash
cd "$(dirname "$0")" || exit 1
nohup ./danserver 100000 >/dev/null 2>&1 &
sleep 1s
nohup python -u ./actor.py > ./actor_out.log 2>&1 &
sleep 1s
nohup python -u ./game.py > ./game_out.log 2>&1 &
