import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from transformers import BertTokenizer, BertModel
from model.transformer import TransformerModel
from model.transformer_new import Transformer
from model.CHAN import ContextAttention
from model.torchcrf import CRF
from model.mia import MutualIterativeAttention


class BertContextNLU(nn.Module):

    def __init__(self, config, opt, num_labels=2, num_slot_labels=144):
        super(BertContextNLU, self).__init__()

        #决定是否引入相关模块
        self.use_mha = getattr(opt, 'use_mha', False)
        self.use_disan = getattr(opt, 'use_disan', False)
        self.use_label_embed = getattr(opt, 'use_label_embed', False)

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.num_labels = num_labels
        self.num_slot_labels = num_slot_labels

        # 使用中文BERT模型
        self.bert = BertModel.from_pretrained(r'C:\Users\hp\Desktop\jb\bert-base-chinese',
                                              output_hidden_states=True, output_attentions=True)

        # 添加中文分词器作为类属性（可选）
        self.tokenizer = BertTokenizer.from_pretrained(r'C:\Users\hp\Desktop\jb\bert-base-chinese')

        self.dropout = nn.Dropout(0.1)
        self.hidden_size = config.hidden_size
        self.rnn_hidden = opt.rnn_hidden

        # 中文文本通常需要更大的上下文窗口
        self.transformer_model = TransformerModel(ninp=self.hidden_size,
                                                  nhead=4,
                                                  nhid=64,
                                                  nlayers=2,
                                                  dropout=0.1)

        # 调整模型维度以更好地适应中文特性
        self.transformer_encoder = Transformer(hidden_dim=self.hidden_size,
                                               model_dim=256,
                                               num_heads=2,
                                               dropout=0.1)

        # DiSAN结构
        self.conv1 = nn.Conv1d(self.hidden_size, self.hidden_size, 3, padding=1)
        self.conv2 = nn.Conv1d(self.hidden_size, self.hidden_size, 3, padding=1)
        self.fc1 = nn.Linear(2 * self.hidden_size, self.rnn_hidden)

        # 上下文注意力
        self.context_encoder = ContextAttention(self.device)

        # LSTM更适合中文序列建模
        self.rnn = nn.LSTM(input_size=self.hidden_size,
                           hidden_size=self.rnn_hidden,
                           batch_first=True,
                           num_layers=1,
                           bidirectional=True)  # 改为双向LSTM

        # 分类器
        self.classifier_rnn = nn.Linear(2 * self.rnn_hidden, num_labels)  # 修改为2*因为双向LSTM
        nn.init.xavier_normal_(self.classifier_rnn.weight)
        self.classifier_bert = nn.Linear(self.hidden_size, num_labels)
        nn.init.xavier_normal_(self.classifier_bert.weight)
        self.classifier_transformer = nn.Linear(self.rnn_hidden * 4, num_labels)
        nn.init.xavier_normal_(self.classifier_transformer.weight)

        # 标签嵌入
        self.clusters = nn.Parameter(torch.randn(num_labels, config.hidden_size).float(), requires_grad=True)
        self.mapping = nn.Linear(config.hidden_size, self.rnn_hidden)

        # 槽位预测
        self.slot_rnn = nn.LSTM(input_size=self.hidden_size + 2 * self.rnn_hidden,  # 修改为2*
                                hidden_size=self.rnn_hidden,
                                batch_first=True,
                                bidirectional=True,
                                num_layers=1)
        self.slot_classifier = nn.Linear(2 * self.rnn_hidden, num_slot_labels)
        self.crf = CRF(self.num_slot_labels)

        # 互迭代注意力
        self.mia_encoder = MutualIterativeAttention(self.device)

        # 自注意力
        self.linear1 = nn.Linear(config.hidden_size, 256)
        self.linear2 = nn.Linear(4 * 256, config.hidden_size)
        self.tanh = nn.Tanh()
        self.context_vector = nn.Parameter(torch.randn(256, 4), requires_grad=True)

    def self_attentive(self, last_hidden_states, d, b):
        # 自注意力机制
        vectors = self.context_vector.unsqueeze(0).repeat(b * d, 1, 1)
        h = self.linear1(last_hidden_states)  # (b*d, t, h)
        scores = torch.bmm(h, vectors)  # (b*d, t, 4)
        scores = nn.Softmax(dim=1)(scores)  # (b*d, t, 4)
        outputs = torch.bmm(scores.permute(0, 2, 1), h).view(b * d, -1)  # (b*d, 4h)
        pooled_output = self.linear2(outputs)  # (b*d, h)
        pooled_output = pooled_output.view(b, d, self.hidden_size)  # (b,d,h)
        return pooled_output

    def mha(self, pooled_output, d, b):
        # input should be (d,b,h)
        pooled_output = pooled_output.view(d, b, self.hidden_size)
        # src_mask = self.transformer_model.generate_square_subsequent_mask(d).to(self.device)
        pooled_output = self.transformer_model(pooled_output, src_mask=None)
        pooled_output = pooled_output.view(b, d, self.hidden_size)
        return pooled_output

    def label_embed(self, y_caps, y_masks, rnn_out, d, b):
        last_hidden, clusters, hidden, att = self.bert(y_caps, attention_mask=y_masks)
        # clusters = self.mapping(clusters) # (n, 256)

        gram = torch.mm(clusters, clusters.permute(1, 0))  # (n, n)
        rnn_out = rnn_out.reshape(b * d, self.hidden_size)  # (b*d, 768)
        weights = torch.mm(rnn_out, clusters.permute(1, 0))  # (b*d, n)
        logits = torch.mm(weights, torch.inverse(gram))
        logits = logits.view(b, d, self.num_labels)

        return logits

    def DiSAN(self, pooled_output, d, b):
        # input should be (b,h,d)
        pooled_score = pooled_output.view(b, self.hidden_size, d)
        pooled_score = torch.sigmoid(self.conv1(pooled_score))
        pooled_score = self.conv2(pooled_score)
        pooled_score = F.softmax(pooled_score, dim=-1)
        pooled_score = pooled_score.view(b, d, self.hidden_size)
        pooled_output = pooled_score * pooled_output
        return pooled_output

    def forward(self, result_ids, result_token_masks, result_masks, lengths, result_slot_labels, labels, y_caps,
                y_masks):
        """        输入:
        result_ids:         (b, d, t)  批次,对话轮次,token
        result_token_masks: (b, d, t)  token掩码
        result_masks:       (b, d)      对话轮次掩码
        lengths:            (b)         实际对话轮次长度
        result_slot_labels: (b, d, t)   槽位标签
        labels:             (b, d, l)   意图标签
        y_caps:             (n, t)      标签文本
        y_masks:            (n, t)      标签文本掩码
        """
        print(f"Token IDs range: {result_ids.min()} - {result_ids.max()}")
        # BERT编码
        b, d, t = result_ids.shape
        result_ids = torch.clamp(result_ids, min=0, max=21127)
        result_ids = result_ids.view(-1, t)
        result_token_masks = result_token_masks.view(-1, t)

        # 移除强制截断，改为检查并处理异常值
        if result_ids.max() >= self.tokenizer.vocab_size or result_ids.min() < 0:
            print(f"警告: 输入ID超出词汇表范围，进行适当处理")
            result_ids = torch.clamp(result_ids, min=0, max=self.tokenizer.vocab_size - 1)

        # 获取BERT输出
        bert_output = self.bert(result_ids, attention_mask=result_token_masks)
        last_hidden_states, pooled_output, hidden_states, attentions = bert_output.last_hidden_state, bert_output.pooler_output, bert_output.hidden_states, bert_output.attentions
        pooled_output = pooled_output.view(b, d, self.hidden_size)

        # 自注意力
        pooled_output = self.self_attentive(last_hidden_states, d, b)

        # 上下文注意力
        pooled_output, ffscores = self.context_encoder(pooled_output, result_masks)

        # 双向LSTM处理
        rnn_out, _ = self.rnn(pooled_output)
        rnn_out = self.dropout(rnn_out)
        logits = self.classifier_rnn(rnn_out)

        # 移除填充
        logits_no_pad = []
        labels_no_pad = []
        for i in range(b):
            logits_no_pad.append(logits[i, :lengths[i], :])
            labels_no_pad.append(labels[i, :lengths[i], :])
        logits = torch.cat(logits_no_pad, dim=0)
        labels = torch.cat(labels_no_pad, dim=0)

        # 槽位预测
        slot_vectors = last_hidden_states  # (b*d,t,h)
        intent_context = rnn_out.unsqueeze(2).repeat(1, 1, t, 1).reshape(-1, t, 2 * self.rnn_hidden)  # 修改为2*

        slot_inputs = torch.cat([slot_vectors, intent_context], dim=-1)
        slot_rnn_out, _ = self.slot_rnn(slot_inputs)
        slot_rnn_out = self.dropout(slot_rnn_out)
        slot_out = self.slot_classifier(slot_rnn_out)
        slot_out = slot_out.view(-1, self.num_slot_labels)

        return logits, labels, slot_out