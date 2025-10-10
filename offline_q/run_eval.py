"""Evaluation launcher reconstructed from screenshots.
流程:
1. (可选) 清理 GPU 残留 python 进程
2. 关闭可能占用的端口 9080, 9088 (actor / game server)
3. 启动评估用游戏服务器 GdAITest （路径示例 /home/service/blq/guandan/eval）
4. 启动 actor.py (带 --actor_port 9080, --pretrained_checkpoint 指向模型, --players 0,2)
5. 启动 client.py 若干实例 (连接 game_server localhost:9088, 传递 --actor_port 9080, --client_index 各位置)
6. Ctrl+C 优雅退出。

注意: 具体参数名需与 actor.py / client.py 实际实现保持一致；如果现有脚本参数不同请相应修改。
"""
import sys
import os
import time
import subprocess
from typing import List
import socket

current_dir = os.path.dirname(os.path.abspath(__file__))
ACTOR_PYTHON = '/root/miniconda/envs/actor/bin/python'

def launch(cmd, cwd=None, quiet=False):
	return subprocess.Popen(
		cmd,
		cwd=cwd,
		stdout=(subprocess.DEVNULL if quiet else None),
		stderr=(subprocess.DEVNULL if quiet else None),
		shell=isinstance(cmd, str)
	)

def main():
	processes: List[subprocess.Popen] = []
	client_indices = [0, 1, 2, 3]
	# Use the same default game port as training
	actor_port = 23456
	game_port = 23456

	try:
		# Step 1: GPU 残留清理 (类 Unix 环境可用)
		if os.name != 'nt':
			gpu_clean = "nvidia-smi | grep python | awk '{print $5}' | xargs -r kill -9"
			try:
				p = launch(gpu_clean, cwd=current_dir, quiet=True); processes.append(p)
			except Exception:
				pass

		# Step 2: 端口清理
		if os.name != 'nt':
			for pnum in (actor_port, game_port):
				port_clean = f"lsof -t -i :{pnum} | xargs -r kill -9"
				try:
					p = launch(port_clean, cwd=current_dir, quiet=True); processes.append(p)
				except Exception:
					pass

		# Step 3: 启动评估服务器
		# 假设执行目录 (示例) /home/service/blq/guandan/eval, 二进制 ./GdAITest
		server_exec_dir = '../linux'
		server_cmd = ['./GdAITest']
		p = subprocess.Popen(server_cmd, cwd=server_exec_dir)
		processes.append(p)
		time.sleep(0.5)
  
		# Step 4: 启动 actor
		# 自动查找 learner_torch/ckpt_bak 下最新的 .pth 权重文件作为预训练权重
		ckpt_dir = os.path.join(os.path.dirname(current_dir), 'learner_torch', 'ckpt_bak')
		checkpoint = None
		try:
			if os.path.isdir(ckpt_dir):
				files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pth')]
				if files:
					# 以数字名排序（文件名格式如 0.pth, 1.pth 或 ppo{n}.pth）
					def key_fn(n):
						try:
							return int(os.path.splitext(n)[0])
						except Exception:
							return n
					files = sorted(files, key=key_fn)
					checkpoint = os.path.join(ckpt_dir, files[-1])
		except Exception:
			checkpoint = None

		if checkpoint is None:
			checkpoint = './models/q_180.00k_epoch_0.pth'

		actor_cmd = [
			ACTOR_PYTHON, os.path.join('..', 'actor_torch', 'actor.py'),
			'--actor_port', str(actor_port),
			'--pretrained_checkpoint', checkpoint,
			'--players', '0,2'
		]
		p = subprocess.Popen(actor_cmd, cwd=current_dir)
		processes.append(p)
		time.sleep(0.5)

		# Step 5: 启动客户端（使用比赛协议客户端）
		comp_client_script = os.path.join('..', 'wintest', 'competition_client', 'torch_client.py')
		key_map = {0: 'a1', 1: 'b1', 2: 'a2', 3: 'b2'}
		for user_position in client_indices:
			key = key_map.get(user_position, f'k{user_position}')
			client_cmd = [
				ACTOR_PYTHON, comp_client_script,
				'--game_server', f'ws://localhost:{game_port}/',
				'--key', key,
				'--client_index', str(user_position),
				'--actor_host', 'localhost',
				'--action_port', str(6000 + user_position),
			]
			p = subprocess.Popen(client_cmd, cwd=current_dir)
			processes.append(p)
			print(f'[Eval] 启动客户端 {user_position} (key={key})')
			time.sleep(0.5)

		print('所有客户端已启动，按 Ctrl+C 结束评估。')
		while True:
			time.sleep(1)

	except KeyboardInterrupt:
		print('\n收到终止信号，正在关闭所有进程...')
	finally:
		for p in processes:
			try: p.terminate()
			except Exception: pass
		for p in processes:
			try: p.wait(timeout=5)
			except Exception:
				try: p.kill()
				except Exception: pass
		print('所有进程已关闭。')
		sys.exit(0)

if __name__ == '__main__':
	main()

