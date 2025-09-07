import torch as t
from torch.utils.data import Dataset, DataLoader
import pickle
from config import opt
from sklearn.model_selection import train_test_split
import numpy as np
from keras.preprocessing.sequence import pad_sequences


class Turns:
    def __init__(self, token_ids, slot_ids, maxlen=None):
        # 动态设置最大长度或使用默认值
        max_length = maxlen if maxlen is not None else 60
        token_ids, mask = self.load_data([token_ids], max_length)
        slot_ids, _ = self.load_data([slot_ids], max_length)
        self.token_ids = token_ids[0]  # 去掉batch维度
        self.slot_ids = slot_ids[0]  # 去掉batch维度
        self.attention_masks = mask[0]  # 去掉batch维度

    def load_data(self, X, maxlen=60):  # 添加maxlen参数
        input_ids = pad_sequences(X, maxlen=maxlen, dtype="long", truncating="post", padding="post")
        attention_masks = []
        for seq in input_ids:
            seq_mask = [float(i > 0) for i in seq]
            attention_masks.append(seq_mask)
        return input_ids, attention_masks


class CoreDataset(Dataset):

    def __init__(self, data, dic, slot_dic, opt):
        self.data = data
        self.dic = dic
        self.slot_dic = slot_dic
        self.opt = opt
        self.num_labels = len(dic)
        self.num_slot_labels = len(slot_dic)

        self.X_turns, self.Y_turns = self.postprocess()
        self.num_data = len(self.data)

    def postprocess(self):
        X_turns = []  # 存储所有对话的Turns对象列表
        Y_turns = []  # 存储所有对话的标签列表

        for dialog in self.data:
            dialog_turns = []
            dialog_labels = []

            for utt in dialog:
                token_ids, slot_ids, label_list = utt
                # 提取标签值，因为label是[0]格式
                label = label_list[0] if isinstance(label_list, (list, tuple)) else label_list
                # 为每个utterance创建Turns对象
                turn = Turns(token_ids, slot_ids)
                dialog_turns.append(turn)
                dialog_labels.append(label)

            X_turns.append(dialog_turns)
            Y_turns.append(dialog_labels)
        return X_turns, Y_turns

    def __getitem__(self, index):
        # 获取一个对话的所有utterance
        dialog_turns = self.X_turns[index]
        dialog_labels = self.Y_turns[index]

        # 将对话中的所有utterance的token_ids, slot_ids, masks拼接起来
        all_token_ids = np.stack([turn.token_ids for turn in dialog_turns], axis=0)
        all_slot_ids = np.stack([turn.slot_ids for turn in dialog_turns], axis=0)
        all_masks = np.stack([turn.attention_masks for turn in dialog_turns], axis=0)

        print(all_token_ids)
        print(all_slot_ids)
        print(all_masks)

        # 创建组合的Turns对象
        combined_turn = type('CombinedTurns', (), {})()
        combined_turn.token_ids = all_token_ids
        combined_turn.slot_ids = all_slot_ids
        combined_turn.attention_masks = all_masks

        # 修复标签处理 - 使用one-hot编码但保持正确类型
        new_labels = t.zeros((len(dialog_labels), self.num_labels))
        for i, label in enumerate(dialog_labels):
            new_labels[i, label] = 1  # 直接设置对应位置为1

        return combined_turn, new_labels

    def __len__(self):
        return len(self.X_turns)


def collate_fn(batch):
    X_turns, Y_update = zip(*batch)

    # 获取每个对话的utterance数量
    num_utterances = [i.token_ids.shape[0] for i in X_turns]
    max_utterances = max(num_utterances)
    max_token_len = max([i.token_ids.shape[1] for i in X_turns])
    num_labels = Y_update[0].shape[1]

    # 初始化结果张量
    result_ids = t.zeros((len(X_turns), max_utterances, max_token_len)).long()
    result_token_masks = t.zeros((len(X_turns), max_utterances, max_token_len)).long()
    result_slot_labels = t.zeros((len(X_turns), max_utterances, max_token_len)).long()
    result_labels = t.ones((len(X_turns), max_utterances, num_labels)) * -1
    result_masks = t.zeros((len(X_turns), max_utterances)).long()

    # 填充数据
    for i, (turn, labels) in enumerate(zip(X_turns, Y_update)):
        utt_count = turn.token_ids.shape[0]
        token_len = turn.token_ids.shape[1]

        result_ids[i, :utt_count, :token_len] = t.Tensor(turn.token_ids)
        result_token_masks[i, :utt_count, :token_len] = t.Tensor(turn.attention_masks)
        result_slot_labels[i, :utt_count, :token_len] = t.Tensor(turn.slot_ids)
        result_labels[i, :utt_count, :] = labels
        result_masks[i, :utt_count] = 1  # 标记有效的utterance位置

    return result_ids, result_token_masks, result_masks, t.LongTensor(num_utterances), result_slot_labels, result_labels


def get_dataloader_context(data, dic, slot_dic, opt):
    dataset = CoreDataset(data, dic, slot_dic, opt)
    batch_size = opt.batch_size
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=False,
                      collate_fn=collate_fn)

######################################################################

if __name__ == '__main__':
    
    with open(opt.dic_path_with_tokens, 'rb') as f:
        dic = pickle.load(f)
    with open(opt.slot_path, 'rb') as f:
        slot_dic = pickle.load(f)
    with open(opt.train_path, 'rb') as f:
        train_data = pickle.load(f)
    np.random.seed(0)

    indices = np.arange(len(train_data)) #np.random.permutation(len(train_data))
    train = np.array(train_data, dtype = object)[indices[:int(len(train_data)*0.7)]]
    test = np.array(train_data, dtype = object)[indices[int(len(train_data)*0.7):]]

    train_loader = get_dataloader_context(train, dic, slot_dic, opt)

    for result_ids, result_token_masks, result_masks, lengths, result_slot_labels, result_labels in train_loader:
        print(result_ids[0])
        print(result_token_masks[0])
        print(result_masks[0])
        print(lengths[0])
        print(result_slot_labels[0])
        print(result_labels[0])
    