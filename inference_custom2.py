import torch
import sentencepiece as spm

from torch_custom.gpt import GPT2,GPT2Config

# https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())

def generate_text_simple(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=None):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        
        # Temperature scalingを適用
        logits = logits / temperature
        
        # Top-k samplingを適用（オプション）
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        
        # Softmaxで確率分布に変換
        probs = torch.softmax(logits, dim=-1)
        
        # 確率分布からサンプリング
        idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)

    return idx

def generate_and_print_sample(model, tokenizer, device, start_context, temperature=0.7, top_k=50):
    model.eval()  # 必ず評価モードに
    context_size = model.embedding.position_embeddings.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, 
            idx=encoded,
            max_new_tokens=50, 
            context_size=context_size,
            temperature=temperature,  # 追加
            top_k=top_k  # 追加
        )
    
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    decoded_text = decoded_text.replace('<s>', '').replace('</s>', '').replace('<unk>', '')
    print(decoded_text.replace("\n", " "))


if __name__ == "__main__":

    device = "cuda"
    seed = 123
    torch.manual_seed(seed)

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.Load("./examples/pretrain/results/tokenizer/spm.model")


    config = GPT2Config(max_len=256,
                        seed=seed,
                        vocab_size=32000,
                        num_blocks=6,
                        hidden_size=512,
                        num_heads=8)
    model = GPT2(config)

    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size())
    #     print(model.state_dict()[param_tensor])

    model.load_state_dict(torch.load(f"./results/model_custom.pt"))
    model.eval()
    model = model.to("cuda")

    # Print model's state_dict
    print("Model's state_dict:")
    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size())
    #     print(model.state_dict()[param_tensor])
    generate_and_print_sample(
        model, tokenizer, device, "日本の首都は、",
        temperature=0.7, top_k=50
    )

    generate_and_print_sample(
        model, tokenizer, device, "日本の首都は、",
        temperature=1.0, top_k=30
    )