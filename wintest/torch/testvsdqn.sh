#!/bin/bash
cd "$(dirname "$0")" || exit 1
nohup ./danserver 10 >/dev/null  2>&1 &
sleep 0.5s
nohup python ../danzero/client0.py >/dev/null 2>&1 &
# /root/miniconda3/envs/guandan/bin/python /home/zhaoyp/guandan_tog/wintest/random_clien0.py 2>&1 &
sleep 0.5s
nohup python ./client1.py --resfile res$1vdqn.log > /dev/null  
# /root/miniconda3/envs/guandan/bin/python /home/zhaoyp/guandan_tog/wintest/newversion/my/client1.py --resfile res$1v9.log 2>&1 &
sleep 0.5s
sleep 0.5s
nohup python ../danzero/client2.py >/dev/null 2>&1 &
sleep 0.5s
nohup python ./client3.py >/dev/null 2>&1 &
sleep 0.5s
nohup python ../danzero/actor.py >/dev/null 2>&1 &
sleep 0.5s
nohup python ./actor.py --iter $1 >/dev/null  2>&1 &

echo $1
