
import torch
from  torch.utils.data import Dataset, DataLoader
import tiktoken
import os
import urllib.request
import sentencepiece as spm

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from torch_custom.gpt import GPT2,GPT2Config
from torch_custom.optim import AdamW,Sgd
from torch_custom.nn import cross_entropy
from tqdm import tqdm
import numpy as np
import hashlib
import sys
import copy
import torch.nn as nn


# https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride, cache_dir="./cache", 
                 encode_chunk_size=1000000):
        self.max_length = max_length
        self.stride = stride
        self.cache_dir = cache_dir
        
        os.makedirs(self.cache_dir, exist_ok=True)
        
        text_hash = hashlib.md5(txt.encode()).hexdigest()
        self.cache_file = os.path.join(
            self.cache_dir, 
            f"tokens_{text_hash}_{max_length}_{stride}.npy"
        )
        
        if os.path.exists(self.cache_file):
            print(f"Loading cached tokens from {self.cache_file}")
            self.token_ids = np.load(self.cache_file, mmap_mode='r')
            total_tokens = len(self.token_ids)
        else:
            print(f"Tokenizing in chunks and caching to {self.cache_file}")
            
            # EOS, BOSのIDを取得
            eos_id = tokenizer.eos_id()
            bos_id = tokenizer.bos_id()
            print(f"Using EOS ID: {eos_id}, BOS ID: {bos_id}")
            
            # テキストを行に分割
            lines = txt.split('\n')
            print(f"Processing {len(lines)} lines")
            
            # 各行をトークン化してEOS+BOSで結合
            all_token_ids = []
            for line in tqdm(lines, desc="Tokenizing lines", unit="line"):
                if line.strip():  # 空行をスキップ
                    # 行をトークン化
                    line_tokens = tokenizer.encode(line)
                    # BOS + トークン + EOSを追加
                    all_token_ids.extend([bos_id] + line_tokens + [eos_id])
                    
                    # メモリ解放
                    del line_tokens
            
            # NumPy形式で保存
            token_array = np.array(all_token_ids, dtype=np.int32)
            np.save(self.cache_file, token_array)
            print(f"Cached {len(token_array)} tokens")
            
            # メモリ解放
            del all_token_ids
            del token_array
            
            # メモリマップモードで再オープン
            self.token_ids = np.load(self.cache_file, mmap_mode='r')
            total_tokens = len(self.token_ids)
        
        assert total_tokens > max_length, \
            "Number of tokenized inputs must at least be equal to max_length+1"
        
        self.start_indices = list(range(0, total_tokens - max_length, stride))
    
    def __len__(self):
        return len(self.start_indices)
    
    def __getitem__(self, idx):
        start_idx = self.start_indices[idx]
        
        input_chunk = self.token_ids[start_idx:start_idx + self.max_length]
        target_chunk = self.token_ids[start_idx + 1:start_idx + self.max_length + 1]
        
        return torch.tensor(input_chunk.copy(), dtype=torch.long), \
               torch.tensor(target_chunk.copy(), dtype=torch.long)

def create_dataloader_v1(txt, batch_size=4, max_length=256, 
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):

    # Initialize the tokenizer
    # tokenizer = tiktoken.get_encoding("gpt2")
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.Load("./examples/pretrain/results/tokenizer/spm.model")

    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx


# https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # only show integer labels on x-axis

    # Create a second x-axis for tokens seen
    ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
    ax2.plot(tokens_seen, train_losses, alpha=0)  # Invisible plot for aligning ticks
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # Adjust layout to make room
    plt.savefig(f"./results/loss-plot-custom.pdf")
    # plt.show()


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    # print("input_batch:",input_batch)
    # print("target_batch:",target_batch)
    logits = model(input_batch.to(torch.int32))
    #print("logits:",logits.flatten(0, 1))
    loss = cross_entropy(logits.flatten(0, 1), target_batch.flatten().to(torch.int32))
    # loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())

    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def train_model_simple(model, model2, train_loader, val_loader, optimizer, optimizer2, device, num_epochs,
                       eval_freq, eval_iter, save_freq, start_context, tokenizer):
    # Initialize lists to track losses and tokens seen
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    assert torch.allclose(model.embedding.token_embeddings.weight.data,
                            model2.embedding.token_embeddings.weight.data,
                            atol=1e-05)
    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode
        model2.train()  # Set model to training mode
        
        for input_batch, target_batch in tqdm(train_loader):
            optimizer.zero_grad() # Reset loss gradients from previous batch iteration
            optimizer2.zero_grad() # Reset loss gradients from previous batch iteration
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss2 = calc_loss_batch(input_batch, target_batch, model2, device)

            if(global_step>=1):
                with torch.no_grad():
                    # 差分の絶対値を計
                    print("########### before loss.backward #######################")
                    diff = torch.abs(model2.embedding.token_embeddings.weight.grad - model.embedding.token_embeddings.weight.grad)

                    # 最大値とそのインデックスを取得
                    max_diff_value = torch.max(diff)
                    max_diff_index = torch.argmax(diff)

                    # 多次元インデックスに変換
                    max_diff_location = torch.unravel_index(max_diff_index, diff.shape)

                    print(">>> 勾配")
                    print(f"最大差分の値: {max_diff_value.item()}")
                    print(f"位置（フラット）: {max_diff_index.item()}")
                    print(f"位置（多次元）: {tuple(idx.item() for idx in max_diff_location)}")

                    # 上位5個の差分を取得
                    k = 100
                    top_k_values, top_k_indices = torch.topk(diff.flatten(), k)

                    print(f"\n上位{k}個の差分:")
                    for i, (value, flat_idx) in enumerate(zip(top_k_values, top_k_indices)):
                        location = torch.unravel_index(flat_idx, diff.shape)
                        loc_tuple = tuple(idx.item() for idx in location)
                        print(f"{i+1}. 位置{loc_tuple}: 差分={value.item()}")
                    

                    # 差分の絶対値を計算
                    diff = torch.abs(model2.embedding.token_embeddings.weight.data - model.embedding.token_embeddings.weight.data)
 
                    # 最大値とそのインデックスを取得
                    max_diff_value = torch.max(diff)
                    max_diff_index = torch.argmax(diff)

                    # 多次元インデックスに変換
                    max_diff_location = torch.unravel_index(max_diff_index, diff.shape)

                    print(">>> weight")
                    print(f"最大差分の値: {max_diff_value.item()}")
                    print(f"位置（フラット）: {max_diff_index.item()}")
                    print(f"位置（多次元）: {tuple(idx.item() for idx in max_diff_location)}")
                    # 上位5個の差分を取得
                    k = 100
                    top_k_values, top_k_indices = torch.topk(diff.flatten(), k)

                    print(f"\n上位{k}個の差分:")
                    for i, (value, flat_idx) in enumerate(zip(top_k_values, top_k_indices)):
                        location = torch.unravel_index(flat_idx, diff.shape)
                        loc_tuple = tuple(idx.item() for idx in location)
                        print(f"{i+1}. 位置{loc_tuple}: 差分={value.item()}")
            # assert torch.allclose(loss,
            #                       loss2,
            #                       atol=1e-06)
            loss.backward() # Calculate loss gradients
            loss2.backward() # Calculate loss gradients
            optimizer.step() # Update model weights using loss gradients
            optimizer2.step() # Update model weights using loss gradients
            tokens_seen += input_batch.numel()

            global_step += 1

            if global_step==0:
                assert torch.allclose(model.embedding.dx.data,
                                    model2.embedding.dx.data,
                                    atol=1e-10)
            
            if(global_step%1==0):
                with torch.no_grad():
                    print("########### after loss.backward #######################")

                    model_grad_np = model.embedding.token_embeddings.weight.grad.clone().cpu().numpy()
                    np.savetxt(f'model_sm_grad_np_iter{global_step}.txt', model_grad_np)
                    model2_grad_np = model2.embedding.token_embeddings.weight.grad.clone().cpu().numpy()
                    np.savetxt(f'model_grad_np_iter{global_step}.txt', model2_grad_np)
                    model_np = model.embedding.token_embeddings.weight.data.clone().cpu().numpy()
                    np.savetxt(f'model_sm_data_np_iter{global_step}.txt', model_np)
                    model2_np = model2.embedding.token_embeddings.weight.data.clone().cpu().numpy()
                    np.savetxt(f'model_data_np_iter{global_step}.txt', model2_np)
                    model_dx_np = model.embedding.dx.data.clone().reshape(-1,model.embedding.dx.size(-1)).cpu().numpy()
                    np.savetxt(f'model_sm_dx_np_iter{global_step}.txt', model_dx_np)
                    model2_dx_np = model2.embedding.dx.data.clone().reshape(-1,model2.embedding.dx.size(-1)).cpu().numpy()
                    np.savetxt(f'model_dx_np_iter{global_step}.txt', model2_dx_np)
                    
                    print(">>> shape:")
                    print(f"model.embedding.token_embeddings.weight.grad:{model.embedding.token_embeddings.weight.grad.shape}")
                    print(f"model2.embedding.token_embeddings.weight.grad:{model2.embedding.token_embeddings.weight.grad.shape}")
                    print(f"model.embedding.token_embeddings.weight.data:{model.embedding.token_embeddings.weight.data.shape}")
                    print(f"model2.embedding.token_embeddings.weight.data:{model2.embedding.token_embeddings.weight.data.shape}")
                    print(f"model.embedding.dx.data:{model.embedding.dx.data.shape}")
                    print(f"model2.embedding.dx.data:{model2.embedding.dx.data.shape}")

                    # 差分の絶対値を計算
                    diff = torch.abs(model2.embedding.token_embeddings.weight.grad - model.embedding.token_embeddings.weight.grad)

                    # 最大値とそのインデックスを取得
                    max_diff_value = torch.max(diff)
                    max_diff_index = torch.argmax(diff)

                    # 多次元インデックスに変換
                    max_diff_location = torch.unravel_index(max_diff_index, diff.shape)

                    print(">>> 勾配")
                    print(f"最大差分の値: {max_diff_value.item()}")
                    print(f"位置（フラット）: {max_diff_index.item()}")
                    print(f"位置（多次元）: {tuple(idx.item() for idx in max_diff_location)}")

                    # 上位5個の差分を取得
                    k = 100
                    top_k_values, top_k_indices = torch.topk(diff.flatten(), k)

                    print(f"\n上位{k}個の差分:")
                    for i, (value, flat_idx) in enumerate(zip(top_k_values, top_k_indices)):
                        location = torch.unravel_index(flat_idx, diff.shape)
                        loc_tuple = tuple(idx.item() for idx in location)
                        print(f"{i+1}. 位置{loc_tuple}: 差分={value.item()}")
                    

                    # 差分の絶対値を計算
                    diff = torch.abs(model2.embedding.token_embeddings.weight.data - model.embedding.token_embeddings.weight.data)
 
                    # 最大値とそのインデックスを取得
                    max_diff_value = torch.max(diff)
                    max_diff_index = torch.argmax(diff)

                    # 多次元インデックスに変換
                    max_diff_location = torch.unravel_index(max_diff_index, diff.shape)

                    print(">>> weight")
                    print(f"最大差分の値: {max_diff_value.item()}")
                    print(f"位置（フラット）: {max_diff_index.item()}")
                    print(f"位置（多次元）: {tuple(idx.item() for idx in max_diff_location)}")
                    # 上位5個の差分を取得
                    k = 100
                    top_k_values, top_k_indices = torch.topk(diff.flatten(), k)

                    print(f"\n上位{k}個の差分:")
                    for i, (value, flat_idx) in enumerate(zip(top_k_values, top_k_indices)):
                        location = torch.unravel_index(flat_idx, diff.shape)
                        loc_tuple = tuple(idx.item() for idx in location)
                        print(f"{i+1}. 位置{loc_tuple}: 差分={value.item()}")
            if global_step==3:
                exit()
            # assert torch.allclose(model.embedding.token_embeddings.weight.grad,
            #                       model2.embedding.token_embeddings.weight.grad,
            #                       atol=1e-06)
            # assert torch.allclose(model.embedding.token_embeddings.weight.data,
            #                       model2.embedding.token_embeddings.weight.data,
            #                       atol=1e-05)

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}",flush=True)
                # Print a sample text after each epoch
                generate_and_print_sample(
                    model, tokenizer, device, start_context
                )            
                # Print a sample text after each epoch
                generate_and_print_sample(
                    model2, tokenizer, device, start_context
                )            
            if global_step % save_freq == 0:
                # epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
                # plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

                # save every saving steps
                torch.save(model.state_dict(), f"./results/train/model_{global_step}.pt")


    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.embedding.position_embeddings.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))  # Compact print format
    model.train()


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx


def train():

    os.makedirs("./results/train",exist_ok=True)
    # file_path = "the-verdict.txt"
    # url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
    file_path = "./examples/pretrain/results/tokenizer/tokenizer_corpus.txt"
    url=""

    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode('utf-8')
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text_data = file.read()

    # First 99 characters
    print(text_data[:99])

    # Last 99 characters
    print(text_data[-99:])

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.Load("./examples/pretrain/results/tokenizer/spm.model")
    # tokenizer = tiktoken.get_encoding("gpt2")
    total_characters = len(text_data)
    # total_tokens = len(tokenizer.encode(text_data))
    # total_tokens = len(tokenizer.encode(text_data))

    print("Characters:", total_characters)
    # print("Tokens:", total_tokens)

    # replace \n to <eos><bos>, and add <bos> to header of text_data
    #text_data = text_data.replace('\n', "</s><s>")
    #text_data = "<s>" + text_data
    # Train/validation ratio
    train_ratio = 0.99
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]
    del text_data

    device = "cuda"
    seed = 123
    torch.manual_seed(seed)

    config = GPT2Config(max_len=256,
                        seed=seed,
                        vocab_size=32000,
                        num_blocks=6,
                        hidden_size=512,
                        num_heads=8)
    model = GPT2(config)
    model2 = copy.deepcopy(model) # self made

    # TODO: implement here
    torch.manual_seed(config.seed)
    # replace only token_embeddings to nn.Embedding
    model2.embedding.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0).to("cuda")
    model_size = sum(t.numel() for t in model.parameters())
    print(f"model size: {model_size/10**6:.2f}M params")
    # model = model.to("cuda")
    print(config.max_len)
    for name, param in model.named_parameters():
        print(name)
    

    train_loader = create_dataloader_v1(
        train_data,
        batch_size=12,
        max_length=config.max_len,
        stride=config.max_len,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        val_data,
        batch_size=12,
        max_length=config.max_len,
        stride=config.max_len,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    # Sanity check

    # if total_tokens * (train_ratio) < config.max_len:
    #     print("Not enough tokens for the training loader. "
    #         "Try to lower the `GPT_CONFIG_124M['context_length']` or "
    #         "increase the `training_ratio`")

    # if total_tokens * (1-train_ratio) < config.max_len:
    #     print("Not enough tokens for the validation loader. "
    #         "Try to lower the `GPT_CONFIG_124M['context_length']` or "
    #         "decrease the `training_ratio`")

    # print("Train loader:")
    # for x, y in train_loader:
    #     print(x.shape, y.shape)

    # print("\nValidation loader:")
    # for x, y in val_loader:
    #     print(x.shape, y.shape)

    print(">>> Calclate training & validation tokens")
    train_tokens = 0
    for input_batch, target_batch in train_loader:
        train_tokens += input_batch.numel()

    val_tokens = 0
    for input_batch, target_batch in val_loader:
        val_tokens += input_batch.numel()

    print("Training tokens:", train_tokens)
    print("Validation tokens:", val_tokens)
    print("All tokens:", train_tokens + val_tokens)

    # Note:
    # Uncomment the following code to calculate the execution time
    # import time
    # start_time = time.time()

    torch.manual_seed(123)

    params = [model.embedding.token_embeddings.weight,
                model.embedding.position_embeddings.weight,
                model.ln.weight, model.ln.bias, model.ln.alpha, 
                model.lm_head.weight
                ]
    for i in range(config.num_blocks):
        params.extend([
                        model.decoder[i].ln1.weight, model.decoder[i].ln1.bias, model.decoder[i].ln1.alpha,
                        model.decoder[i].attn.attn.c_attn.weight, model.decoder[i].attn.attn.c_attn.bias,
                        model.decoder[i].attn.c_proj.weight, model.decoder[i].attn.c_proj.bias,
                        model.decoder[i].ln2.weight, model.decoder[i].ln2.bias,model.decoder[i].ln2.alpha,
                        model.decoder[i].feed_forward.c_fc.weight, model.decoder[i].feed_forward.c_fc.bias, 
                        model.decoder[i].feed_forward.c_proj.weight, model.decoder[i].feed_forward.c_proj.bias, 
                        ])        
    print("model.parameters:",model.parameters())
    print("model:",model)
    optimizer = AdamW(params, lr=1e-4, weight_decay=0.1) # TODO: fix error
    #optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

    params2 = [model2.embedding.token_embeddings.weight,
            model2.embedding.position_embeddings.weight,
            model2.ln.weight, model2.ln.bias, model2.ln.alpha, 
            model2.lm_head.weight
            ]
    for i in range(config.num_blocks):
        params2.extend([
                    model2.decoder[i].ln1.weight, model2.decoder[i].ln1.bias, model2.decoder[i].ln1.alpha,
                    model2.decoder[i].attn.attn.c_attn.weight, model2.decoder[i].attn.attn.c_attn.bias,
                    model2.decoder[i].attn.c_proj.weight, model2.decoder[i].attn.c_proj.bias,
                    model2.decoder[i].ln2.weight, model2.decoder[i].ln2.bias,model2.decoder[i].ln2.alpha,
                    model2.decoder[i].feed_forward.c_fc.weight, model2.decoder[i].feed_forward.c_fc.bias, 
                    model2.decoder[i].feed_forward.c_proj.weight, model2.decoder[i].feed_forward.c_proj.bias, 
                    ])        
    optimizer2 = AdamW(params2,lr=1e-4,weight_decay=0.1)

    num_epochs = 1
    train_losses, val_losses, tokens_seen = train_model_simple(
        model,model2, train_loader, val_loader, optimizer, optimizer2, device,
        num_epochs=num_epochs, eval_freq=1000, eval_iter=5, save_freq=10000,
        start_context="<s>日本の首都は、", tokenizer=tokenizer
    )

    # Note:
    # Uncomment the following code to show the execution time
    # end_time = time.time()
    # execution_time_minutes = (end_time - start_time) / 60
    # print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

    # TODO: implement saving model
    # TODO: save every saving steps
    torch.save(model.state_dict(), './results/train/model_custom.pt')
    torch.save(model, "./results/train/model_full.pt")

    #model = GPT2()
    #model.load_state_dict(torch.load('model.pt'))
    #model.eval()


if __name__ == "__main__":
    train()