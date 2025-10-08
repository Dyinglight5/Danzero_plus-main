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

## simple_dist 目录说明
为满足新增需求（Actor 生成 (τ,a,Q(τ,a),r)，Learner 用 Loss= (Q(τ,a)-r)^2 训练并周期下发权重），新增 `simple_dist/` 示例目录，不影响原有代码。

### 文件结构
- `simple_dist/model.py` 简单 Q 网络（MLP）。
- `simple_dist/utils.py` 占位状态编码与简易 ReplayBuffer（目前训练脚本未直接用 buffer，而是即时 batch）。
- `simple_dist/simple_train.py` 多进程：若干 Actor + Learner + 参数服务器(Parameter Server)。
- `simple_dist/simple_test.py` 加载训练完的权重做推理演示。

### 训练流程简述
1. Learner 初始化 Q 网络并广播初始 `state_dict`。
2. 每个 Actor 接收最新参数，生成伪环境状态 `τ`（示例里用随机向量），前向得到所有 Q(τ,·)。
3. 采用 epsilon-greedy 选动作 `a`，记录当前 Q(τ,a) 与构造的 reward（示例中为动作索引归一化+噪声）。
4. 聚合若干条后放入样本队列。
5. Learner 从样本队列取满一个 batch，计算 `Loss = mean((Q(τ,a)-r)^2)`，反向传播更新参数。
6. 每隔若干训练 step 重新广播最新权重，Actor 随后使用新参数继续采样。
7. 定期保存权重到 `simple_dist_q.pt`。

### 运行
训练：
```bash
python simple_dist/simple_train.py
```
测试：
```bash
python simple_dist/simple_test.py
```

### 接入真实平台需替换的部分
| 组件 | 目前示例 | 真实接入建议 |
|------|----------|--------------|
| 状态编码 `encode_state` | 随机向量 | 解析 WebSocket Deal / RequestAction JSON：手牌 one-hot、己方/对手剩余牌数、当前回合最大牌结构、级牌等 |
| reward | 伪造：基于动作索引 | 回合/局末胜负、出牌质量评分、潜在 shaped reward |
| 动作空间 | 固定 10 | 来自服务器给的 `actions` 列表长度 N，Q 网络输出 N（需动态映射或使用最大上限+mask） |
| 采样结束条件 | 步数上限 | 实际小局或对局结束（GameResult） |
| 进程通信 | multiprocessing.Queue | 可升级成 ZMQ / gRPC 或与现有 actor_torch 同步机制融合 |

### 与现有架构融合思路
可以让现有 `actor_torch` 在生成 GAE 数据时额外输出 (τ,a,Q(τ,a),r)，或单独跑一个 Q 学习通路用于动作预筛。当前示例提供最小可运行骨架，便于快速验证 loss 与参数广播逻辑。

### 限制
示例未做：
- 持久化 replay / 优先级采样
- 动态动作数支持（需对网络输出或 masking 进行改造）
- 真正的环境同步与非法动作过滤

欢迎基于此骨架扩展到真实掼蛋平台。