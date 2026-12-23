import torch
import logging

import torch.nn as nn
import random

from torch_custom.embedding import Embedding
from torch_custom.activation import Gelu
from torch_custom.nn import Dropout ,ScaledDotProductAttention, Dyt
from torch_custom.linear import Linear
from torch_custom.tensor import split, add, fork, spy, batch_expand


class GPTConfig:
    def __init__(self,**kwargs):
        # kwargs.items(): dict type
        # refer:https://note.nkmk.me/python-dict-keys-values-items/
        # setattr: equal `self.key=value`
        # refer:https://magazine.techacademy.jp/magazine/28372
        for key, value in kwargs.items():
            setattr(self, key, value)

class GPT2Config(GPTConfig):
    def __init__(self, 
                 vocab_size=50257, 
                 max_len=1024, 
                 attn_pdrop=0.1,
                 embed_pdrop=0.1,
                 resid_pdrop=0.1,
                 seed = 0,
                 num_blocks=12,
                 hidden_size =768,
                 num_heads=12,
                 **kwargs):
        self.num_heads = num_heads # attenton head number
        self.num_blocks = num_blocks # GPTDecoder block number（stack number of Decoder layer）
        self.hidden_size = hidden_size # input size of hidden layer（hidden_size）
        self.attn_pdrop = attn_pdrop
        self.embed_pdrop = embed_pdrop
        self.resid_pdrop = resid_pdrop # dropout ration in Transformer Decoder block
        self.vocab_size = vocab_size

        # refer:https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/configuration_gpt2.py
        self.max_len = max_len # n_positions, and max_position_embedding
        self.intermediate_size = self.hidden_size*4
        self.head_dim = self.hidden_size // self.num_heads
        self.seed = seed

class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embeddings = Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.position_embeddings = Embedding(config.max_len, config.hidden_size)
        self.dropout = Dropout(config.embed_pdrop, config.seed)

    def forward(self,input_ids):
        seq_length = input_ids.size(1)
        # CAUTION! input_ids must be dtype==torch.int32. not torch.long.
        position_ids = torch.arange(seq_length, dtype=torch.int32, device=input_ids.device).unsqueeze(0)

        token_embeddings = self.token_embeddings(input_ids) 

        position_embeddings = self.position_embeddings(position_ids)

        position_embeddings = position_embeddings.view(1, 1,-1)
        position_embeddings = batch_expand(position_embeddings,token_embeddings.size(0))
        position_embeddings = position_embeddings.view(token_embeddings.size(0),token_embeddings.size(1),-1)

        hidden_state = add(token_embeddings, position_embeddings)

        hidden_state = self.dropout(hidden_state)

        return hidden_state


class AttentionHead(nn.Module):
    def __init__(self, config): 
        super(AttentionHead, self).__init__()
        torch.manual_seed(config.seed)
        self.c_attn = Linear(config.hidden_size, 3*config.hidden_size, bias=True).to(torch.float32).to("cuda")
        self.n_embd = config.hidden_size
        self.n_head = config.num_heads
        self.sdpa = ScaledDotProductAttention()

    def forward(self, hidden_state):
        B, T, C = hidden_state.size() 
        out  = self.c_attn(hidden_state)
        out = split(out, self.n_embd, 2)
        q = out[0]
        k = out[1]
        v = out[2]
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # mask = torch.tril(torch.ones(1,T,T)).unsqueeze(0).to(hidden_state.device)
        mask = torch.tril(torch.ones(T,T))
        mask = mask.flatten()
        # print("mask.size():",mask.shape)
        mask = mask.to(torch.float32)
        mask = mask.to("cuda")

        attn_outputs = self.sdpa(q,k,v,mask)
        attn_outputs = attn_outputs.transpose(1, 2).contiguous()
        attn_outputs = attn_outputs.view(B, T, C) # re-assemble all head outputs side by side

        return attn_outputs

class MultiheadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        # self.heads = nn.ModuleList([AttentionHead(config) for _ in range(config.num_heads)])
        self.attn = AttentionHead(config)
        torch.manual_seed(config.seed)
        self.c_proj = Linear(config.hidden_size, config.hidden_size, bias=True).to(torch.float32).to("cuda")
        self.attn_dropout = Dropout(config.attn_pdrop, config.seed) 
    
    def forward(self, x):
        x = self.attn(x)
        x = self.c_proj(x)
        x = self.attn_dropout(x)
        return x

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        torch.manual_seed(config.seed)
        self.c_fc = Linear(config.hidden_size, 
                           config.intermediate_size, 
                           bias=True).to(torch.float32).to("cuda")
        self.gelu =  Gelu()
        torch.manual_seed(config.seed)
        self.c_proj = Linear(config.intermediate_size, 
                             config.hidden_size, 
                             bias=True).to(torch.float32).to("cuda")
        torch.manual_seed(config.seed)
        self.dropout = Dropout(config.resid_pdrop, config.seed)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self,config,debug=False):
        super().__init__()
        self.ln1 = Dyt(config.hidden_size).to("cuda")
        self.attn = MultiheadAttention(config)
        self.ln2 = Dyt(config.hidden_size).to("cuda")
        self.feed_forward = FeedForward(config)

        self.dx = None
        self.debug = debug
        if debug:
            self.dx = torch.Tensor()

    def forward(self, x):

        # implementation for test
        if self.debug:
            x = spy(x,self.dx)

        # https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
        # Masked Multi-head Attention+add(residual connection）+layernorm: https://data-analytics.fun/2020/07/16/understanding-layer-normalization/
        x1,x2 = fork(x)
        x = add(x1, self.attn(self.ln1(x2))) 

        # (Feed Forward）+ add(residual connection）+layernorm: https://data-analytics.fun/2020/07/16/understanding-layer-normalization/
        x3,x4 = fork(x)
        x = add(x3, self.feed_forward(self.ln2(x4)))
        return x

class GPT2(nn.Module):
    def __init__(self,config):
        super().__init__()
        # token_embedding & position embedding
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        self.embedding = Embeddings(config).to("cuda")
        # decoder blocks
        self.decoder = nn.ModuleList([Block(config) for _ in range(config.num_blocks)])
        self.ln = Dyt(config.hidden_size).to("cuda")
        torch.manual_seed(config.seed)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False).to("cuda")
        # weight tying (same as tests/python/gpt2_fp32.py): token embedding shares the weight with lm_head
        # https://paperswithcode.com/method/weight-tying
        self.embedding.token_embeddings.weight = self.lm_head.weight

        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_blocks)**0.5)

        # self.dlogits = torch.Tensor()

    def forward(self,inputs,labels=None):
        x = inputs
        x = self.embedding(x)

        # Transformer decoder
        for block in self.decoder:
            x = block(x)
        x = self.ln(x)

        logits = self.lm_head(x.to(torch.float32))

        # logits = spy(logits,self.dlogits)   #TODO: remove here. spy of dx before input lm_head.backward

        return logits

