"""Launcher script reconstructed from provided screenshots.
功能:
1. 杀掉占用端口或 GPU 上遗留 python 进程 (可选)
2. 启动多组游戏服务器 (GdAITest) - 每组使用不同配置文件 config_i.json
3. 启动 learner 进程 (示例传参) —— 可按需调整 batch_size/datapool_size/offline_training 等参数
4. 启动 actor 进程 (示例传参) —— 指定 epsilon 列表, 预训练 q_network.pth, player 列表
5. 为每个 server 启动多个 client（位置 0,1,2,3）
6. Ctrl+C 时优雅终止所有子进程

注意:
- 脚本假设当前目录下存在 learner.py / actor.py / client.py 以及 configs/config_{i}.json
- Windows 下的 lsof / awk / xargs 命令不可用，如在 Windows 使用请自行调整端口清理逻辑。
- 为安全起见，默认注释 GPU/端口清理命令，可按需打开。
"""
import sys
import os
import time
import subprocess
from pathlib import Path
from typing import List

current_dir = os.path.dirname(os.path.abspath(__file__))
# Absolute python executables for the two conda environments you created.
# Change these paths if your conda install is in a different location.
ACTOR_PYTHON = '/root/miniconda/envs/actor/bin/python'
LEARNER_PYTHON = '/root/miniconda/envs/learner/bin/python'

def run_subprocess(cmd, cwd=None, hide_output=False):
	# 统一返回 Popen 对象，hide_output 控制输出去向
	if hide_output:
		return subprocess.Popen(
			cmd, cwd=cwd,
			stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
			shell=isinstance(cmd, str)
		)
	else:
		return subprocess.Popen(cmd, cwd=cwd, shell=isinstance(cmd, str))

def main():
	processes: List[subprocess.Popen] = []
	# collect opened log file handles so we can close them on exit
	log_files = []
	client_indices = [0, 1, 2, 3]
	# num_server = 50  # 从截图推断
	num_server = 1
	start_port = 23456  # 起始端口

	# 这些命令中的 lsof / awk / xargs 只在类 Unix 下可用，Windows 请注释
	# 清理 GPU 残留 python 进程 (截图里类似: nvidia-smi | grep python | awk '{print $5}' | xargs -r kill -9)
	gpu_clean_cmd = "nvidia-smi | grep python | awk '{print $5}' | xargs -r kill -9"
	# 清理端口占用: lsof -t -i :{port} | xargs -r kill -9

	try:
		if os.name != 'nt':
			try:
				p = run_subprocess(gpu_clean_cmd, cwd=current_dir, hide_output=True)
				processes.append(p)
			except Exception:
				pass

		# 批量清理端口
		if os.name != 'nt':
			for i in range(num_server):
				port = start_port + i
				clean_cmd = f"lsof -t -i :{port} | xargs -r kill -9"
				p = run_subprocess(clean_cmd, cwd=current_dir, hide_output=True)
				processes.append(p)

		# 启动游戏服务器 (GdAITest) 假设执行文件在仓库 linux/ 目录
		# 若路径不同请修改 exec_dir
		exec_dir = '../linux'
		server_binary = './GdAITest'
		# 确保可执行权限
		try:
			if os.name != 'nt':
				subprocess.run(['chmod', '+x', server_binary], cwd=exec_dir, check=False)
		except Exception:
			pass
		for i in range(num_server):
			cmd = [server_binary]
			# 使用 shell=False (列表) 以避免转义问题
			p = subprocess.Popen(cmd, cwd=exec_dir)
			processes.append(p)
			print(f'[Launcher] start game server {i}')
			# 给服务端充足时间建立 WebSocket 监听
			time.sleep(0.5)

		# 启动 learner
		# 示例命令: python learner.py --learning_rate 1e-3 --batch_size 4096 --datapool_size 1000000 --log_freq 1 --offline_training True
		# learner_cmd = [
    #   'python', '../learner_torch/learner.py'
    # ]
		# 使用当前解释器运行，保证在激活的 conda 环境中
		learner_cmd = [
		LEARNER_PYTHON, '../learner_torch/learner.py',
			# 降低阈值以更快触发训练与日志写入
			'--batch_size', '128',
			'--pool_size', '1024',
			'--training_freq', '1',
      '--ckpt_save_freq', '100',
			# 如需无视接收频率，可追加 '--keep_training', 'True'
		]
		# learner stdout/stderr -> offline_q/learner.log
		learner_log_path = os.path.join(current_dir, 'learner.log')
		learner_log = open(learner_log_path, 'a')
		log_files.append(learner_log)
		p = subprocess.Popen(learner_cmd, cwd=current_dir, stdout=learner_log, stderr=subprocess.STDOUT)
		processes.append(p)
		time.sleep(0.5)

		# 启动 actor
		# 示例: python actor.py --eps 0.001,0.0001,10000000 --pretrained_checkpoint ./q_network.pth --player 0,1,2,3
		# actor_cmd = [
		# 	'python', '../actor_torch/actor.py',
		# ]
		actor_cmd = [
		ACTOR_PYTHON, '../actor_torch/actor.py',
			'--eps', '0.001,0.0001,10000000',
			'--pretrained_checkpoint', './q_network.pth',
			'--player', '0,1,2,3'
		]
		# actor stdout/stderr -> offline_q/actor.log
		actor_log_path = os.path.join(current_dir, 'actor.log')
		actor_log = open(actor_log_path, 'a')
		log_files.append(actor_log)
		p = subprocess.Popen(actor_cmd, cwd=current_dir, stdout=actor_log, stderr=subprocess.STDOUT)
		processes.append(p)
		time.sleep(1.5)

		# 启动 clients: 每个 server 的同一端口 + 用户位置
		# 使用新的比赛协议客户端：wintest/competition_client/torch_client.py
		key_map = {0: 'a1', 1: 'b1', 2: 'a2', 3: 'b2'}
		comp_client_script = '../wintest/competition_client/torch_client.py'
		for i in range(num_server):
			port = start_port + i
			for user_position in client_indices:
				key = key_map.get(user_position, f'k{user_position}')
				client_cmd = [
					ACTOR_PYTHON, comp_client_script,
					'--game_server', f'ws://localhost:{port}/',
					'--key', key,
					'--client_index', str(user_position),
					'--actor_host', 'localhost',
					'--action_port', str(6000 + user_position),
				]
				# 输出重定向到独立日志，方便定位连接问题
				log_file = open(os.path.join(current_dir, f'client_{port}_{user_position}.log'), 'w')
				p = subprocess.Popen(client_cmd, cwd=current_dir, stdout=log_file, stderr=subprocess.STDOUT)
				processes.append(p)
				print(f'[Launcher] start client {port} position:{user_position} key:{key} -> {comp_client_script}')

		print('\n所有进程已启动，按 Ctrl+C 终止。')
		while True:
			time.sleep(1)
	except KeyboardInterrupt:
		print('\n收到终止信号，正在关闭所有子进程...')
	finally:
		for p in processes:
			try:
				p.terminate()
			except Exception:
				pass
		for p in processes:
			try:
				p.wait(timeout=5)
			except Exception:
				try:
					p.kill()
				except Exception:
					pass
		# close any opened log files
		for lf in log_files:
			try:
				lf.close()
			except Exception:
				pass
		print('所有子进程已关闭。')
		sys.exit(0)


if __name__ == '__main__':
	main()

