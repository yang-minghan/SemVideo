import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import os

def soft_clip_loss(preds, targs, temp=0.07,bidirectional=False):
    preds = F.normalize(preds, dim=1)

    targs = F.normalize(targs, dim=1)
    clip_clip = (targs @ targs.T)/temp
    brain_clip = (preds @ targs.T)/temp
    loss = -(brain_clip.log_softmax(-1) * clip_clip.softmax(-1)).sum(-1).mean()
    if bidirectional:
        loss2 = -(brain_clip.T.log_softmax(-1) * clip_clip.softmax(-1)).sum(-1).mean()
        loss = (loss + loss2)/2
    return loss

def cosine_anneal(start, end, steps):
    return end + (start - end)/2 * (1 + torch.cos(torch.pi*torch.arange(steps)/(steps-1)))


class InfoNCE(nn.Module):
    def __init__(self, temperature=0.1):
        """
        初始化 InfoNCE 模块
        :param temperature: 温度参数，用于缩放 logits，默认为 0.1
        """
        super(InfoNCE, self).__init__()
        self.temperature = temperature

    def forward(self, z, z_pos, z_negs):
        """
        计算 InfoNCE 损失
        :param z: 输入嵌入向量 (batch_size, embedding_dim)
        :param z_pos: 正样本嵌入向量 (batch_size, embedding_dim)
        :param z_negs: 负样本嵌入向量 (batch_size, num_negatives, embedding_dim)
        :return: InfoNCE 损失
        """
        # 对输入向量进行归一化，确保嵌入向量范围在 [-1, 1]
        z = F.normalize(z, p=2, dim=-1)+1e-8
        z_pos = F.normalize(z_pos, p=2, dim=-1)+1e-8
        z_negs = F.normalize(z_negs, p=2, dim=-1)+1e-8

        # 计算正样本的相似度
        pos_sim = torch.sum(z * z_pos, dim=-1) / self.temperature

        # 计算负样本的相似度
        # z.unsqueeze(1): (batch_size, 1, embedding_dim)
        # z_negs.transpose(1, 2): (batch_size, embedding_dim, num_negatives)
        neg_sim = torch.matmul(z.unsqueeze(1), z_negs.transpose(1, 2)).squeeze(1) / self.temperature

        # 扩展 pos_sim 的维度以匹配 neg_sim
        pos_sim = pos_sim.unsqueeze(1)

        # 拼接正样本和负样本的相似度
        logits = torch.cat([pos_sim, neg_sim], dim=1)
        # 创建标签
        # labels 为 0，表示正样本的 logits 对应的目标是正确的
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)

        # 计算 InfoNCE 损失
        loss = nn.CrossEntropyLoss()(logits, labels)

        return loss


def load_ckpt_only_ridge(model):
    # 加载权重文件
    checkpoint = torch.load('/home/yl/ssd_new/pretrain_weights/mindeye2/final_multisubject_subj07/last.pth', map_location='cpu')
    print("检查点包含的键:", checkpoint.keys())
    
    state_dict = checkpoint['model_state_dict']
    
    # 筛选出 ridge 模块的参数（包含 ridge.linears）
    ridge_state_dict = {key: value for key, value in state_dict.items() if key.startswith('ridge.linears')}
    
    # 去掉 'ridge.' 前缀，确保键名与模型的 ridge 部分匹配
    filtered_ridge_state_dict = {key.replace('ridge.', ''): value for key, value in ridge_state_dict.items()}
    
    # 获取模型 ridge 部分的实际参数键
    model_keys = model.ridge.state_dict().keys()
    print("模型期望的 ridge 参数键:", model_keys)
    
    # 进一步筛选，只保留模型期望的键
    final_ridge_state_dict = {key: value for key, value in filtered_ridge_state_dict.items() if key in model_keys}
    
    # 加载参数（strict=False 允许忽略缺失的键）
    model.ridge.load_state_dict(final_ridge_state_dict, strict=False)
    print("ridge 参数加载成功！")

    del checkpoint


def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def Batch_InfoNCE(preds, targets, temp=0.1):

    preds = F.normalize(preds, dim=1)

    targets = F.normalize(targets, dim=1)

    labels = torch.arange(preds.size(0)).long().to(preds.device)

    similarity = torch.mm(preds, targets.T)/ temp

    info_nce_loss_forward = nn.CrossEntropyLoss()(similarity, labels)

    return info_nce_loss_forward