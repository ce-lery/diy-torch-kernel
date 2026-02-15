import numpy as np
import torch
import torch.nn.functional as F
import logging
import random
import torch.nn as nn

# class GPTConfig:
#     def __init__(self,**kwargs):
#         # kwargs.items(): dictionary type
#         # refer:https://note.nkmk.me/python-dict-keys-values-items/
#         # setattr: add 「self.key=value」to self
#         # refer:https://magazine.techacademy.jp/magazine/28372
#         for key, value in kwargs.items():
#             setattr(self, key, value)

# class GPT2Config(GPTConfig):
#     def __init__(self, 
#                  vocab_size=50257, 
#                  max_len=1024, 
#                  attn_pdrop=0.1,
#                  embed_pdrop=0.1,
#                  resid_pdrop=0.1,
#                  seed = 123,
#                  num_blocks=12,
#                  hidden_size =768,
#                  num_heads=12,
#                  **kwargs):
#         self.num_heads = num_heads # attenton head number
#         self.num_blocks = num_blocks # GPTDecoder block number(the number of Decoder Block stacks)
#         self.hidden_size = hidden_size # the input number of hidden layer
#         self.attn_pdrop = attn_pdrop
#         self.embed_pdrop = embed_pdrop
#         self.resid_pdrop = resid_pdrop# dropout ration of Transformer Decoder
#         self.vocab_size = vocab_size
#         # refer:https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/configuration_gpt2.py
#         self.max_len = max_len # n_positions, and max_position_embeddings
#         self.intermediate_size = self.hidden_size*4
#         self.head_dim = self.hidden_size // self.num_heads
#         self.seed = seed

class DyTAnswer(nn.Module):
    def __init__(self, num_features, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value).to(torch.float32).to("cuda")
        self.weight = nn.Parameter(torch.ones(num_features)).to(torch.float32).to("cuda")
        self.bias = nn.Parameter(torch.zeros(num_features)).to(torch.float32).to("cuda")

        # self.alpha = self.alpha
        # self.weight = self.weight.to("cuda")
        # self.bias = self.bias.to("cuda")

        torch.Tensor.retain_grad(self.alpha)
        torch.Tensor.retain_grad(self.weight)
        torch.Tensor.retain_grad(self.bias)

        # self.weight = nn.Parameter(torch.Tensor([1,2,3,4]))
        # self.bias = nn.Parameter(torch.Tensor([0.1,0.2,0.3,0.4]))

    def forward(self, x):
        #logger.debug("\nself.alpha:\n{self.alpha}")
        #logger.debug("\nself.weight:\n{self.weight}")
        #logger.debug("\nself.bias:\n{self.bias}")
        x = torch.tanh(self.alpha * x)
        #logger.debug("\ntanh(ax):\n{x}")
        return x * self.weight + self.bias

class EmbeddingsAnswer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(config.max_len, config.hidden_size)
        self.dropout = nn.Dropout(config.embed_pdrop)

    def forward(self,input_ids):
        # 入力系列に対する位置IDを作成
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        # print("position_ids:",position_ids)
        # トークン埋め込みと位置埋め込みを作成
        token_embeddings = self.token_embeddings(input_ids) # vocab_size行hidden_size列のtensorにマッピング
        # print("token embedding:\n",token_embeddings)
        position_embeddings = self.position_embeddings(position_ids)
        # print("position embedding:\n",position_embeddings)
        # トークン埋め込みと位置埋め込みを組み合わせる
        hidden_state = token_embeddings + position_embeddings
        # print("hidden state:\n",hidden_state)
        # hidden_state = self.layer_norm(hidden_state)  # 層正規化
        hidden_state = self.dropout(hidden_state)  # ドロップアウト
        # print("hidden state after drop:\n",hidden_state)
        return hidden_state

def scaled_dot_product_attention(query, key, value, mask=None):
    dim_k = key.size(-1)
    scores = (query@key.transpose(-2,-1))

    #print(f"q@k^T weight ({scores.shape}):\n",scores)
    scores /= (dim_k**0.5)

    #print(f"w/ksize weight ({scores.shape}):\n",scores)

    if mask is not None:
        scores = scores.masked_fill(mask==0,float("-inf"))
        #print(f"masked_fill weight ({scores.shape}): \n",scores)

    weights = F.softmax(scores, dim=-1)
    out = weights @ value

    return out,weights

# def scaled_dot_product_attention_for_attention_head(query, key, value, mask=None):
#     dim_k = key.size(-1)
#     scores = (query @ key.transpose(-2, -1)) / (dim_k**0.5) 

#     if mask is not None:
#         scores = scores.masked_fill(mask==0,float("-inf"))

#     weights = F.softmax(scores, dim=-1)
#     weights = weights @ value

#     return weights

class ATConfig:
    hidden_size = 4
    num_heads = 2
    attn_pdrop = 0
    resid_pdrop = 0
    embed_pdrop = 0
    seed = 1337
    intermediate_size = hidden_size*4
    vocab_size = 5
    max_len = 6

class AttentionHeadAnswer(nn.Module):
    def __init__(self, config): 
        super().__init__()
        # self.q = nn.Linear(config.hidden_size, 3*config.hidden_size, bias=True)
        # self.k = nn.Linear(config.hidden_size, 3*config.hidden_size, bias=True)
        # self.v = nn.Linear(config.hidden_size, 3*config.hidden_size, bias=True)
        torch.manual_seed(config.seed)
        self.c_attn = nn.Linear(config.hidden_size, 3*config.hidden_size, bias=True).to(torch.float32).to("cuda")
        self.c_attn = self.c_attn.to("cuda")
        self.n_embd = config.hidden_size
        self.n_head = config.num_heads

    def forward(self, hidden_state):
        #print("hidden_state:",hidden_state)
        #print("c_attn.weight:",self.c_attn.weight)
        #print("c_attn.bias:",self.c_attn.bias)

        B, T, C = hidden_state.size() 
        out = self.c_attn(hidden_state)
        #print("out:",out)
        q,k,v = out.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        #print("k:",k)
        #print("q:",q)
        #print("v:",v)

        mask = torch.tril(torch.ones(1,T,T)).unsqueeze(0).to(hidden_state.device)
        # mask = torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len)
        attn_outputs,_ = scaled_dot_product_attention(q,k,v,mask)
        attn_outputs = attn_outputs.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        return attn_outputs

class MultiheadAttentionAnswer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # self.heads = nn.ModuleList([AttentionHead(config) for _ in range(config.num_heads)])
        self.attn = AttentionHeadAnswer(config)
        torch.manual_seed(config.seed)
        self.c_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True).to(torch.float32).to("cuda")
        self.c_proj = self.c_proj.to("cuda")
        torch.manual_seed(config.seed)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)

    def forward(self, x):
        # x = torch.cat([h(hidden_state) for h in self.heads], dim=-1)
        x = self.attn(x)
        #print("attn(x)",x)
        x = self.c_proj(x)
        #print("c_proj(x)",x)
        x = self.attn_dropout(x)
        #print("attn_dropout(x)",x)

        return x

class FeedForwardAnswer(nn.Module):
    def __init__(self, config):
        super().__init__()
        torch.manual_seed(config.seed)
        self.c_fc = nn.Linear(config.hidden_size, 
                              config.intermediate_size,
                              bias=True
                              ).to(torch.float32).to("cuda")
        self.gelu =  nn.GELU()
        torch.manual_seed(config.seed)
        self.c_proj = nn.Linear(config.intermediate_size, 
                                config.hidden_size,
                                bias=True
                                ).to(torch.float32).to("cuda")
        torch.manual_seed(config.seed)
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

# Tranformer decoder Block
class BlockAnswer(nn.Module):
    """
    Transformer Decoder Block
    """
    def __init__(self,config):
        super().__init__()
        self.ln1 = DyTAnswer(config.hidden_size)
        self.attn = MultiheadAttentionAnswer(config)
        self.ln2 = DyTAnswer(config.hidden_size)
        self.feed_forward = FeedForwardAnswer(config)

    def forward(self, x):
        # https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
        # Masked Multi-head Attention+add(residual connection）+layernorm: https://data-analytics.fun/2020/07/16/understanding-layer-normalization/
        # print(f"x1({x.shape}):\n",x)
        # print(f"x2({self.attn(self.ln1(x)).shape}):\n ",self.attn(self.ln1(x)))
        x = x + self.attn(self.ln1(x))

        # (Feed Forward）+ add(residual connection）+layernorm: https://data-analytics.fun/2020/07/16/understanding-layer-normalization/
        # print(f"x3({x.shape})\n",x)
        # print(f"x4({self.feed_forward(self.ln2(x)).shape}):\n ",self.feed_forward(self.ln2(x)))
        x = x + self.feed_forward(self.ln2(x))
        return x

class GPT2Answer(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.embedding = EmbeddingsAnswer(config)
        self.decoder = nn.ModuleList([BlockAnswer(config) for _ in range(config.num_blocks)])
        self.ln = nn.LayerNorm(config.hidden_size,bias=True)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size,bias=False)

        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.embedding.token_embeddings.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all 
        # TODO; fix here
        #self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_blocks)**0.5)

    # def _init_weights(self, module):
    #     if isinstance(module, nn.Linear):
    #         torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    #         if module.bias is not None:
    #             torch.nn.init.zeros_(module.bias)
    #     elif isinstance(module, nn.Embedding):
    #         torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # def crop_block_size(self, max_len):
    #     # model surgery to decrease the block size if necessary
    #     # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
    #     # but want to use a smaller block size for some smaller, simpler model
    #     assert max_len <= self.config.max_len
    #     self.config.max_len = max_len
    #     self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:max_len])
    #     for block in self.transformer.h:
    #         if hasattr(block.attn, 'bias'):
    #             block.attn.bias = block.attn.bias[:,:,:max_len,:max_len]

    def forward(self,inputs,labels=None):
        x = inputs
        x = self.embedding(x)
        # print("sgpt embedding:",x)

        # Transformer decoder
        for block in self.decoder:
            x = block(x)
        x = self.ln(x)
        # if labels is not None:
        #     # if we are given some desired targets also calculate the loss
        #     logits = self.lm_head(x)
        #     loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-1)
        # else:
        #     # inference-time mini-optimization: only forward the lm_head on the very last position
        #     logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
        #     loss = None
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(self, idx, config, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= config.max_len else idx[:, -config.max_len:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
