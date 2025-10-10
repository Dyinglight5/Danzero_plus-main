import json
import os
import sys
import warnings
from argparse import ArgumentParser
from functools import reduce
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import zmq
from pyarrow import deserialize, serialize
from ws4py.client.threadedclient import WebSocketClient

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

TORCH_DIR = os.path.join(PROJECT_ROOT, 'torch')
if TORCH_DIR not in sys.path:
    sys.path.append(TORCH_DIR)
try:
    # 优先与旧版 torch 客户端相同的相对导入方式
    from util import card2array, card2num  # type: ignore
except Exception:
    # 退回到包式导入
    from wintest.torch.util import card2array, card2num  # type: ignore

warnings.filterwarnings("ignore")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

RANK_TO_INT = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
    'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14
}
INT_TO_RANK = {v: k for k, v in RANK_TO_INT.items()}
INT_TO_RANK[15] = 'A'
INT_TO_RANK.setdefault(14, 'A')
INT_TO_RANK.setdefault(13, 'K')

LEGACY_RANK = {
    '2': 1, '3': 2, '4': 3, '5': 4, '6': 5, '7': 6, '8': 7, '9': 8,
    'T': 9, 'J': 10, 'Q': 11, 'K': 12, 'A': 13
}


class CompetitionClient(WebSocketClient):
    """比赛协议客户端，仍沿用原有 torch actor 推理接口"""

    def __init__(self, url: str, args: ArgumentParser):
        super().__init__(url)
        self.args = args
        # 注意：ws4py 内部也使用 self.key（bytes）生成 Sec-WebSocket-Key
        # 这里使用 user_key 存储比赛的用户 key，避免覆盖 ws4py 的内部属性
        self.user_key = args.key
        self.mypos = args.client_index
        self.history_action = {0: [], 1: [], 2: [], 3: []}
        self.action_seq = []
        self.action_order = []
        self.remaining = {0: 27, 1: 27, 2: 27, 3: 27}
        self.other_left_hands = [2 for _ in range(54)]
        self.flag = 0
        self.over = []
        self.tongji = {3: 0, 2: 0, 1: 0, -1: 0, -2: 0, -3: 0, 'all': 0}
        self.max_acion = 5000
        self.rank = 1
        self.oppo_rank = 1
        self.playing_self = -1
        self.count_A = 0
        self.count_A_self = 0
        self.count_A_oppo = 0
        self.round_initialized = False
        self.rank_logged = False
        self.handcards_subtracted = False
        self.current_hand = []
        self.tribute_result = []
        self.latest_self_rank = 2
        self.latest_oppo_rank = 2
        self.latest_cur_rank = 2
        self.current_action_indices = []

        # 初始化zmq
        self.context = zmq.Context()
        self.context.linger = 0
        self.socket = self.context.socket(zmq.REQ)
        # 设置超时，避免 actor 未就绪导致长期阻塞
        try:
            self.socket.setsockopt(zmq.RCVTIMEO, 50) 
            self.socket.setsockopt(zmq.SNDTIMEO, 50)
        except Exception:
            pass
        action_port = args.action_port if args.action_port is not None else (6000 + args.client_index)
        self.socket.connect(f'tcp://{args.actor_host}:{action_port}')
        self._actor_endpoint = f'tcp://{args.actor_host}:{action_port}'

    def _reconnect_actor(self):
        try:
            if hasattr(self, 'socket') and self.socket is not None:
                try:
                    self.socket.close(0)
                except Exception:
                    pass
        finally:
            # 重建 REQ 套接字，恢复到可发送状态
            self.socket = self.context.socket(zmq.REQ)
            try:
                self.socket.setsockopt(zmq.RCVTIMEO, 100)
                self.socket.setsockopt(zmq.SNDTIMEO, 100)
            except Exception:
                pass
            self.socket.connect(self._actor_endpoint)

    # ---------------------- WebSocket 回调 ----------------------
    def opened(self):
        try:
            print(f"[client] connected key={self.user_key} pos={self.mypos}")
        except Exception:
            pass

    def closed(self, code, reason=None):
        print(f"Closed down {code} {reason}")

    def received_message(self, message):
        try:
            payload = json.loads(str(message))
            operation = payload.get('operation')
            data = payload.get('data', {})
            # 简要日志，帮助追踪卡住点
            if operation:
                print(f"[client] recv operation={operation}")

            if operation == 'Deal':
                self._handle_deal(data)
            elif operation == 'RequestAction':
                try:
                    # 记录可能存在的 msgIndex，便于在响应时回传（当 requireMsgIndexResponse=true 时生效）
                    self._last_msg_index = payload.get('msgIndex')
                    self._handle_request_action(data)
                except Exception as e:
                    print(f"[client] handle RequestAction error: {e}")
                    # 兜底：回传第一个动作索引 0
                    resp = {"operation": "Action", "actionIndex": 0}
                    if getattr(self, '_last_msg_index', None) is not None:
                        resp['msgIndex'] = self._last_msg_index
                    self.send(json.dumps(resp))
            elif operation == 'PlayCard':
                try:
                    self._handle_play_card(data)
                except Exception as e:
                    print(f"[client] handle PlayCard error: {e}")
            elif operation == 'GameResult':
                self._handle_game_result(data)
            elif operation == 'GameStatistics':
                self._handle_game_statistics(data)
            elif operation == 'ping':
                # 心跳应答
                try:
                    self.send(json.dumps({"operation": "pong"}))
                except Exception:
                    pass
            elif operation == 'Error':
                print(f"Server error: {payload}")
            else:
                # 未知消息，直接记录
                print(f"Unknown message: {payload}")
        except Exception as e:
            print(f"[client] received_message parse error: {e}")

    # ---------------------- 消息处理 ----------------------
    def _handle_deal(self, data: Dict[str, Any]) -> None:
        if not self.round_initialized:
            self._reset_round_state()
            self.round_initialized = True
        self.mypos = data.get('position', self.mypos)
        self.current_hand = data.get('cards', [])
        self.remaining[self.mypos] = len(self.current_hand)
        self.rank_logged = False
        self.handcards_subtracted = False

    def _handle_request_action(self, data: Dict[str, Any]) -> None:
        # 初始化一次其他手牌计数
        if not self.handcards_subtracted:
            for card_idx in card2num(self.current_hand):
                if 0 <= card_idx < len(self.other_left_hands):
                    self.other_left_hands[card_idx] -= 1
            self.handcards_subtracted = True

        # 更新剩余手牌信息
        for info in data.get('publicInfo', []):
            position = info.get('position')
            rest = info.get('rest')
            if position is not None and rest is not None:
                self.remaining[position] = rest
        self.remaining[self.mypos] = len(self.current_hand)

        cur_rank_val = data.get('rank', 2)
        team1_rank = data.get('team1Rank', cur_rank_val)
        team2_rank = data.get('team2Rank', cur_rank_val)

        if self.mypos in (0, 2):
            self_rank_val = team1_rank
            oppo_rank_val = team2_rank
        else:
            self_rank_val = team2_rank
            oppo_rank_val = team1_rank

        self.latest_cur_rank = cur_rank_val
        self.latest_self_rank = self_rank_val
        self.latest_oppo_rank = oppo_rank_val

        if not self.rank_logged:
            self.count_A += int(cur_rank_val == 14)
            self.count_A_self += int(self_rank_val == 14)
            self.count_A_oppo += int(oppo_rank_val == 14)
            self.rank_logged = True

        actions = data.get('actions', [])
        if not actions:
            # 没有动作默认不出
            self.send(json.dumps({"operation": "Action", "actionIndex": 0}))
            return

        converted_actions, action_indices = self._convert_actions(actions)
        self.current_action_indices = action_indices

        legacy_message = {
            'indexRange': len(converted_actions) - 1,
            'actionList': converted_actions,
            'handCards': data.get('cards', []),
            'curRank': self._rank_symbol(cur_rank_val),
            'selfRank': self._rank_symbol(self_rank_val),
            'oppoRank': self._rank_symbol(oppo_rank_val)
        }

        state = self.prepare(legacy_message)
        selected_index = 0
        sent = False
        try:
            self.socket.send(serialize(state).to_buffer())
            sent = True
            act_index = int(deserialize(self.socket.recv()))
            act_index = max(0, min(act_index, len(action_indices) - 1))
            selected_index = action_indices[act_index]
        except Exception as e:
            # 若已发送但未能正常 recv，则 REQ 处于需 recv 状态，需重连避免 EFSM 错误
            if sent:
                self._reconnect_actor()
            # actor 暂不可用或超时，回退到第一个可选动作
            selected_index = action_indices[0]

        response = {
            "operation": "Action",
            "actionIndex": int(selected_index)
        }
        # 当 requireMsgIndexResponse=true 时，需在响应中回传 msgIndex
        if getattr(self, '_last_msg_index', None) is not None:
            response['msgIndex'] = self._last_msg_index
        self.send(json.dumps(response))

    def _handle_play_card(self, data: Dict[str, Any]) -> None:
        position = data.get('position')
        # 服务器在 PlayCard 里可能直接给出 cards 列表，或给出三元动作结构
        raw_cards = data.get('cards', [])
        action_struct = raw_cards
        remaining_cards = data.get('remainingCards')
        # 直接使用列表时作为出牌；否则尝试从结构中提取
        act = data.get('action')
        # 优先按协议识别 PASS: cards 为 ["PASS","PASS","PASS"]
        if isinstance(raw_cards, list) and len(raw_cards) > 0 and isinstance(raw_cards[0], str) and raw_cards[0] == 'PASS':
            cards = []
        elif isinstance(act, str) and act.lower() == 'pass':
            cards = []
        elif isinstance(raw_cards, list):
            cards = self._flatten_cards(raw_cards)
        else:
            cards = self._extract_cards(action_struct)
        card_nums = card2num(cards)

        if position is None:
            return

        action_record = card_nums
        self.action_order.append(position)
        self.action_seq.append(action_record)
        self.history_action[position].append(action_record)

        if position != self.mypos:
            for ele in card_nums:
                if 0 <= ele < len(self.other_left_hands):
                    self.other_left_hands[ele] -= 1
        else:
            self.current_hand = self._remove_cards_from_hand(self.current_hand, cards)
            self.remaining[self.mypos] = len(self.current_hand)

        if remaining_cards is not None:
            self.remaining[position] = remaining_cards
            if remaining_cards == 0 and position not in self.over:
                self.over.append(position)
                self.history_action[position].append([-1])
                self.action_order.append(position)
                self.action_seq.append([-1])

    def _handle_game_result(self, data: Dict[str, Any]) -> None:
        win_list = data.get('winList', [])
        order = self._build_finish_order(win_list)
        legacy_message = {
            'order': order,
            'curRank': self._rank_symbol(self.latest_cur_rank),
            'selfRank': self._rank_symbol(self.latest_self_rank),
            'oppoRank': self._rank_symbol(self.latest_oppo_rank)
        }
        reward = self.get_reward(legacy_message)

        # 将奖励发送给 actor，驱动其整理并推送训练数据到 learner
        # 为避免之前动作阶段的超时导致 REQ 状态机卡住，这里先强制重连一次
        try:
            self._reconnect_actor()
        except Exception:
            pass
        try:
            msg = ('y' if reward >= 0 else 'n') + str(abs(reward))
            self.socket.send(serialize(msg).to_buffer())
            # REQ/REP 必须成对，这里读取一次应答
            _ = self.socket.recv()
        except Exception as e:
            print(f"[client] send reward to actor failed: {e}")

        self.tongji[reward] += 1
        self.tongji['all'] += 1
        self._reset_round_state()
        self.round_initialized = False

    def _handle_game_statistics(self, data: Dict[str, Any]) -> None:
        if getattr(self.args, 'resfile', None):
            with open(self.args.resfile, 'w', encoding='utf-8') as f:
                json.dump({
                    'statistics': data,
                    'tongji': self.tongji
                }, f, ensure_ascii=False, indent=2)

    # ---------------------- 工具方法 ----------------------
    def _reset_round_state(self) -> None:
        self.history_action = {0: [], 1: [], 2: [], 3: []}
        self.action_seq = []
        self.action_order = []
        self.remaining = {0: 27, 1: 27, 2: 27, 3: 27}
        self.other_left_hands = [2 for _ in range(54)]
        self.over = []
        self.flag = 0
        self.playing_self = -1
        self.count_A = 0
        self.count_A_self = 0
        self.count_A_oppo = 0
        self.rank_logged = False
        self.handcards_subtracted = False
        self.current_hand = []

    @staticmethod
    def _convert_actions(actions: List[Dict[str, Any]]) -> Tuple[List[List[Any]], List[int]]:
        converted: List[List[Any]] = []
        indices: List[int] = []
        for idx, item in enumerate(actions):
            index = item.get('index', idx)
            indices.append(index)
            action_struct = item.get('action', [])

            # 兼容仅提供 cards 的情形
            if (not isinstance(action_struct, list) or not action_struct) and 'cards' in item:
                action_struct = ['Unknown', '0', CompetitionClient._flatten_cards(item.get('cards', []))]

            if not isinstance(action_struct, list) or not action_struct:
                converted.append(['PASS', 'PASS', []])
                continue

            if action_struct[0] == 'PASS':
                converted.append(['PASS', 'PASS', []])
                continue

            cards = []
            if len(action_struct) >= 3 and isinstance(action_struct[2], list):
                cards = CompetitionClient._flatten_cards(action_struct[2])
            elif len(action_struct) >= 2 and isinstance(action_struct[1], list):
                cards = CompetitionClient._flatten_cards(action_struct[1])

            converted.append([
                action_struct[0],
                action_struct[1] if len(action_struct) > 1 and isinstance(action_struct[1], str) else '0',
                cards
            ])

        if not converted:
            converted.append(['PASS', 'PASS', []])
            indices.append(0)
        return converted, indices

    @staticmethod
    def _extract_cards(action_struct: Any) -> List[str]:
        if not isinstance(action_struct, list):
            return []
        if not action_struct:
            return []
        if action_struct[0] == 'PASS':
            return []
        if len(action_struct) >= 3 and isinstance(action_struct[2], list):
            return CompetitionClient._flatten_cards(action_struct[2])
        if len(action_struct) >= 2 and isinstance(action_struct[1], list):
            return CompetitionClient._flatten_cards(action_struct[1])
        return []

    @staticmethod
    def _rank_symbol(value: Optional[int]) -> str:
        if value is None:
            return '2'
        return INT_TO_RANK.get(value, '2')

    @staticmethod
    def _build_finish_order(win_list: List[int]) -> List[int]:
        if not win_list:
            return []
        # winList 中的值表示名次，越小越靠前
        order = sorted(range(len(win_list)), key=lambda idx: win_list[idx])
        return order

    @staticmethod
    def _flatten_cards(cards: Any) -> List[str]:
        """将可能包含嵌套列表的牌数组扁平为字符串列表"""
        res: List[str] = []
        if isinstance(cards, list):
            for c in cards:
                if isinstance(c, list):
                    res.extend(CompetitionClient._flatten_cards(c))
                elif isinstance(c, str):
                    res.append(c)
        return res

    @staticmethod
    def _remove_cards_from_hand(hand: List[str], cards: List[str]) -> List[str]:
        hand_copy = hand.copy()
        for card in cards:
            if card in hand_copy:
                hand_copy.remove(card)
        return hand_copy

    # ---------------------- 以下逻辑沿用旧版 ExampleClient ----------------------
    @staticmethod
    def _get_one_hot_array(num_left_cards: int, max_num_cards: int, flag: int) -> np.ndarray:
        if flag == 0:
            one_hot = np.zeros(max_num_cards, dtype=np.int8)
            one_hot[max(0, min(num_left_cards - 1, max_num_cards - 1))] = 1
        else:
            one_hot = np.zeros(max_num_cards + 1, dtype=np.int8)
            one_hot[max(0, min(num_left_cards, max_num_cards))] = 1
        return one_hot

    def prepare(self, message: Dict[str, Any]) -> Dict[str, np.ndarray]:
        num_legal_actions = message['indexRange'] + 1
        legal_actions = [card2num(item[2]) for item in message['actionList']]
        my_handcards = card2array(card2num(message['handCards']))
        my_handcards_batch = np.repeat(my_handcards[np.newaxis, :], num_legal_actions, axis=0)

        cur_rank_legacy = LEGACY_RANK.get(message['curRank'], 1)
        universal_card_flag = self.proc_universal(my_handcards, cur_rank_legacy)
        universal_card_flag_batch = np.repeat(universal_card_flag[np.newaxis, :], num_legal_actions, axis=0)

        count_a = np.array([self.count_A], dtype=np.int8)
        count_a_batch = np.repeat(count_a[np.newaxis, :], num_legal_actions, axis=0)

        count_a_self = np.array([self.count_A_self], dtype=np.int8)
        count_a_self_batch = np.repeat(count_a_self[np.newaxis, :], num_legal_actions, axis=0)

        count_a_oppo = np.array([self.count_A_oppo], dtype=np.int8)
        count_a_oppo_batch = np.repeat(count_a_oppo[np.newaxis, :], num_legal_actions, axis=0)

        other_hands: List[int] = []
        for idx in range(54):
            if self.other_left_hands[idx] == 1:
                other_hands.append(idx)
            elif self.other_left_hands[idx] == 2:
                other_hands.extend([idx, idx])
        other_handcards = card2array(other_hands)
        other_handcards_batch = np.repeat(other_handcards[np.newaxis, :], num_legal_actions, axis=0)

        last_action = card2array(self.action_seq[-1]) if self.action_seq else card2array([-1])
        last_action_batch = np.repeat(last_action[np.newaxis, :], num_legal_actions, axis=0)

        teammate_pos = (self.mypos + 2) % 4
        if self.history_action[teammate_pos] and teammate_pos not in self.over:
            teammate_last = card2array(self.history_action[teammate_pos][-1])
        else:
            teammate_last = card2array([-1])
        teammate_last_batch = np.repeat(teammate_last[np.newaxis, :], num_legal_actions, axis=0)

        my_action_batch = np.zeros_like(my_handcards_batch)
        for idx, action in enumerate(legal_actions):
            my_action_batch[idx, :] = card2array(action)

        down_num_cards_left = self._get_one_hot_array(self.remaining[(self.mypos + 1) % 4], 27, 1)
        down_num_cards_left_batch = np.repeat(down_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

        teammate_num_cards_left = self._get_one_hot_array(self.remaining[(self.mypos + 2) % 4], 27, 1)
        teammate_num_cards_left_batch = np.repeat(teammate_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

        up_num_cards_left = self._get_one_hot_array(self.remaining[(self.mypos + 3) % 4], 27, 1)
        up_num_cards_left_batch = np.repeat(up_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

        if self.history_action[(self.mypos + 1) % 4]:
            down_played_cards = card2array(reduce(lambda x, y: x + y, self.history_action[(self.mypos + 1) % 4]))
        else:
            down_played_cards = card2array([])
        down_played_cards_batch = np.repeat(down_played_cards[np.newaxis, :], num_legal_actions, axis=0)

        if self.history_action[(self.mypos + 2) % 4]:
            teammate_played_cards = card2array(reduce(lambda x, y: x + y, self.history_action[(self.mypos + 2) % 4]))
        else:
            teammate_played_cards = card2array([])
        teammate_played_cards_batch = np.repeat(teammate_played_cards[np.newaxis, :], num_legal_actions, axis=0)

        if self.history_action[(self.mypos + 3) % 4]:
            up_played_cards = card2array(reduce(lambda x, y: x + y, self.history_action[(self.mypos + 3) % 4]))
        else:
            up_played_cards = card2array([])
        up_played_cards_batch = np.repeat(up_played_cards[np.newaxis, :], num_legal_actions, axis=0)

        self_rank = self._get_one_hot_array(LEGACY_RANK.get(message['selfRank'], 1), 13, 0)
        self.rank = RANK_TO_INT.get(message['selfRank'], 2)
        self_rank_batch = np.repeat(self_rank[np.newaxis, :], num_legal_actions, axis=0)

        oppo_rank = self._get_one_hot_array(LEGACY_RANK.get(message['oppoRank'], 1), 13, 0)
        self.oppo_rank = RANK_TO_INT.get(message['oppoRank'], 2)
        oppo_rank_batch = np.repeat(oppo_rank[np.newaxis, :], num_legal_actions, axis=0)

        cur_rank = self._get_one_hot_array(LEGACY_RANK.get(message['curRank'], 1), 13, 0)
        cur_rank_batch = np.repeat(cur_rank[np.newaxis, :], num_legal_actions, axis=0)

        x_batch = np.hstack((
            my_handcards_batch,
            universal_card_flag_batch,
            other_handcards_batch,
            last_action_batch,
            teammate_last_batch,
            down_played_cards_batch,
            teammate_played_cards_batch,
            up_played_cards_batch,
            down_num_cards_left_batch,
            teammate_num_cards_left_batch,
            up_num_cards_left_batch,
            self_rank_batch,
            oppo_rank_batch,
            cur_rank_batch,
            my_action_batch
        ))

        x_no_action = np.hstack((
            my_handcards,
            universal_card_flag,
            other_handcards,
            last_action,
            teammate_last,
            down_played_cards,
            teammate_played_cards,
            up_played_cards,
            down_num_cards_left,
            teammate_num_cards_left,
            up_num_cards_left,
            self_rank,
            oppo_rank,
            cur_rank,
            count_a,
            count_a_self,
            count_a_oppo
        ))

        return {
            'x_batch': x_batch.astype(np.int8),
            'x_no_action': x_no_action.astype(np.float32)
        }

    def proc_universal(self, handCards: np.ndarray, cur_rank: int) -> np.ndarray:
        res = np.zeros(12, dtype=np.int8)

        if handCards[(cur_rank - 1) * 4] == 0:
            return res

        res[0] = 1
        rock_flag = 0
        for i in range(4):
            left, right = 0, 5
            temp = [handCards[i + j * 4] if i + j * 4 != (cur_rank - 1) * 4 else 0 for j in range(5)]
            while right <= 12:
                zero_num = temp.count(0)
                if zero_num <= 1:
                    rock_flag = 1
                    break
                temp.append(handCards[i + right * 4] if i + right * 4 != (cur_rank - 1) * 4 else 0)
                temp.pop(0)
                left += 1
                right += 1
            if rock_flag == 1:
                break
        res[1] = rock_flag

        num_count = [0] * 13
        for i in range(4):
            for j in range(13):
                if handCards[i + j * 4] != 0 and i + j * 4 != (cur_rank - 1) * 4:
                    num_count[j] += 1
        num_max = max(num_count)
        if num_max >= 6:
            res[2:8] = 1
        elif num_max == 5:
            res[3:8] = 1
        elif num_max == 4:
            res[4:8] = 1
        elif num_max == 3:
            res[5:8] = 1
        elif num_max == 2:
            res[6:8] = 1
        else:
            res[7] = 1

        temp_count = 0
        for i in range(13):
            if num_count[i] != 0:
                temp_count += 1
                if i >= 1:
                    if (num_count[i] == 2 and num_count[i - 1] >= 3) or (num_count[i] >= 3 and num_count[i - 1] == 2):
                        res[9] = 1
                    elif num_count[i] == 2 and num_count[i - 1] == 2:
                        res[11] = 1
                if i >= 2:
                    if (
                        num_count[i - 2] == 1 and num_count[i - 1] >= 2 and num_count[i] >= 2
                        or num_count[i - 2] >= 2 and num_count[i - 1] == 1 and num_count[i] >= 2
                        or num_count[i - 2] >= 2 and num_count[i - 1] >= 2 and num_count[i] == 1
                    ):
                        res[10] = 1
            else:
                temp_count = 0
        if temp_count >= 4:
            res[8] = 1
        return res

    def get_reward(self, message: Dict[str, Any]) -> int:
        team = [self.mypos, (self.mypos + 2) % 4]
        order = message.get('order', [])
        rewards = {"1100": 3, "1010": 2, "1001": 1, "0110": -1, "0101": -2, "0011": -3}
        res = ""
        for i in order:
            res += '1' if i in team else '0'
        if len(res) != 4:
            return 0

        cur_rank_value = RANK_TO_INT.get(message.get('curRank'), 2)
        reward_value = rewards.get(res, 0)

        if cur_rank_value == 13:
            if self.rank == 13 and reward_value in (2, 3) and self.playing_self == 1:
                self.playing_self = -1
            elif self.oppo_rank == 13 and reward_value in (-2, -3) and self.playing_self == 0:
                self.playing_self = -1
            else:
                self.playing_self = 1 if reward_value > 0 else 0
        else:
            self.playing_self = 1 if reward_value > 0 else 0

        return reward_value


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--game_server', type=str, default='ws://localhost:23456/', help='游戏服务器地址，形如 ws://host:port/')
    parser.add_argument('--key', type=str, required=True, help='比赛提供的 key，例如 a1/b1/a2/b2')
    parser.add_argument('--client_index', type=int, required=True, help='玩家座位号 0~3')
    parser.add_argument('--actor_host', type=str, default='localhost', help='actor 所在主机')
    parser.add_argument('--action_port', type=int, default=None, help='actor 使用的 ZMQ 端口，默认 6000 + client_index')
    parser.add_argument('--resfile', type=str, default=None, help='保存比赛统计信息的文件')
    parser.add_argument('--ip', type=str, default='localhost')
    parser.add_argument('--action_port_legacy', type=int, default=6000)
    return parser


def build_ws_url(base: str, key: str) -> str:
    # 兼容传入 http/https，自动转换为 ws/wss
    if base.startswith('http://'):
        base = 'ws://' + base[len('http://'):]
    elif base.startswith('https://'):
        base = 'wss://' + base[len('https://'):]
    if not base.endswith('/'):
        base = base + '/'
    return base + key


def main():
    parser = parse_args()
    args, _ = parser.parse_known_args()
    if args.action_port is None:
        args.action_port = 6000 + args.client_index
    ws_url = build_ws_url(args.game_server.rstrip('/'), args.key)
    print(f"[client] connecting url={ws_url} pos={args.client_index} actor={args.actor_host}:{args.action_port}")
    client = CompetitionClient(ws_url, args)
    try:
        client.connect()
        client.run_forever()
    except KeyboardInterrupt:
        client.close()


if __name__ == '__main__':
    main()
