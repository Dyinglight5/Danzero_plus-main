As this work is based on "DanZero: Mastering GuanDan Game with Reinforcement Learning", the code is also built on
the repository "https://github.com/AltmanD/guandan_mcc/tree/main".

## Install
lib needs(If you just train the DMC model, torch is not required):

linux20.04

python=3.8(learner) python=3.6(actor)

tensorflow=1.15.5+nv22.2(learner) or 1.15.4(actor)
https://github.com/NVIDIA/tensorflow/tree/r1.15.5%2Bnv22.02?tab=readme-ov-file
# TensorFlow 1.15 系列
pip install --user nvidia-tensorflow==1.15.5+nv22.11
pip install --user "nvidia-tensorflow[horovod]==1.15.5+nv22.11"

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
采集够actor足够的数据之后，启动训练，通过loss更新权重，更新n步后发送给actor更新权重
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


# 创建 conda 环境（python 3.6）
conda create -n danzero-actor python=3.6 -y

# 激活
conda activate danzero-actor

# 优先使用 conda-forge 安装基础包
conda install -c conda-forge numpy=1.18.5 pyarrow=5.0.0 pyzmq=22.3.0 -y

# 安装 ws4py（conda-forge）
conda install -c conda-forge ws4py=0.5.1 -y

# 安装 PyTorch 1.9.1 CPU 版本（使用 pip wheel via pytorch index）
pip install --index-url https://download.pytorch.org/whl/torch_stable.html torch==1.9.1+cpu torchvision==0.10.1+cpu -f https://download.pytorch.org/whl/torch_stable.html  -i https://pypi.tuna.tsinghua.edu.cn/simple/ --trusted-host pypi.douban.com

# 安装 TensorFlow 1.15.4（CPU） - 如果没有特殊 NV 构建需求，安装 CPU 版更可靠
pip install tensorflow==1.15.4

# 最后安装 pyarrow/其它库（若 conda 步骤未安装）
pip install pyarrow==5.0.0 ws4py==0.5.1 pyzmq==22.3.0 numpy==1.18.5


# 创建 conda 环境（python 3.8）
conda create -n danzero-learner python=3.8 -y

# 激活
conda activate danzero-learner

# 安装基础包
conda install -c conda-forge numpy=1.18.5 pyarrow=5.0.0 pyzmq=22.3.0 -y
conda install -c conda-forge ws4py=0.5.1 -y

# 安装 PyTorch 1.13.1 with CUDA 11.6 (如果机器有 CUDA 11.6 驱动)
# 请根据你的 CUDA 驱动版本调整。常见命令（从 pytorch 官方 index）：
pip install --index-url https://download.pytorch.org/whl/cu116 torch==1.13.1+cu116 torchvision==0.14.1+cu116 -f https://download.pytorch.org/whl/torch_stable.html

# 或者（没有 GPU / 不想用 GPU）安装 CPU 版本：
# pip install --index-url https://download.pytorch.org/whl/torch_stable.html torch==1.13.1+cpu torchvision==0.14.1+cpu -f https://download.pytorch.org/whl/torch_stable.html

# 安装 TensorFlow 1.15.5 对应的 NVIDIA 补丁版本（tensorflow=1.15.5+nv22.2）通常不是 PyPI 官方包。
# 尝试安装通用 tensorflow==1.15.5 CPU 版本（若存在）：
pip install tensorflow==1.15.5 || true

# 如果需要 NVIDIA 特定 wheel（nv22.2），通常需从 NVIDIA NGC 或内部仓库获取 wheel 并用 pip install /path/to/tensorflow-1.15.5+nv22.2.whl 安装。
# 如无法获取，可使用 tensorflow==1.15.5 CPU 版本或在 learner 使用 torch-only（项目可能并不真正运行 TF）。