As this work is based on "DanZero: Mastering GuanDan Game with Reinforcement Learning", the code is also built on
the repository "https://github.com/AltmanD/guandan_mcc/tree/main".

## Install
lib needs(If you just train the DMC model, torch is not required):

linux20.04

python=3.8(learner) python=3.6(actor)

tensorflow=1.15.5+nv22.2(learner) or 1.15.4(actor)

numpy=1.18.5

websocket(ws4py)=0.5.1

pyarrow=5.0.0

pyzmq=22.3.0

torch=1.9.1+cpu(actor) or 1.13.1+cu116(learner)

To realize the communication between dockers, you can refer to https://cloud.tencent.com/developer/article/1013167.
If you use the docker, follow the create_containeder.sh to set docker network.
Then you can enter the learner and use "ssh-keygen -t rsa" to create the pub file and copy this to authorized_keys file in
the actors. After that, edit the /etc/ssh/ssh_config file to set "StrictHostKeyChecking" to be no.
In this way, the dockers can communicate directly.

For convenience of installation, we offer the actor image at 
Link：https://pan.baidu.com/s/1ICAKWF3F-LxraphzqNjYhg?pwd=0704 
Extracted code：0704 

## Run
The direct command to run the code is as below:

actor:
python actor_n/actor.py

learner:
python learner_n/learner.py

Here we offer a start shell file in the learner directory.

## Evaluation

The evaluation code is in the ./wintest directory and we give introduction in the directory.


actor：
给一个s给一个a，产出Q值（DQN），a(可行牌)由服务器发送,s由本地client.py维护(记录各种场地牌的向量数组)
learner:
采集够actor足够的数据之后，启动训练，通过loss更新梯度下降，更新n步后发送给actor更新权重
![alt text](image.png)

DQN
状态(s)+动作(a) -> Q值（当前牌组优先级），取Q最大的牌出

The agent
trajectory data tuple (τ, a, Q(τ, a), r) is sent to the learner to
train the model after one episode terminates. 


![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)

## 运行
run_train.py
run_eval.py