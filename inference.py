import torch
import sentencepiece as spm

# from torch_custom.gpt import GPT2,GPT2Config
from tests.python.gpt2_fp32 import GPT2ConfigAnswer, GPT2Answer


# https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, add_bos=True)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())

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

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.embedding.position_embeddings.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    # デバッグ: エンコード結果を確認
    print(f"Input text: {start_context}")
    print(f"Encoded: {encoded}")
    print(f"Decoded input: {tokenizer.decode(encoded.squeeze(0).tolist())}")

    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )

    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))  # Compact print format
    # model.train()

    # デバッグ: 生成されたトークンIDを確認
    print(f"Generated token IDs: {token_ids}")
    
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print("Final output: ",decoded_text.replace("\n", " "))


if __name__ == "__main__":

    device = "cuda"
    seed = 123
    torch.manual_seed(seed)

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.Load("./examples/pretrain/results/tokenizer/spm.model")


    config = GPT2ConfigAnswer(max_len=256,
                        seed=seed,
                        vocab_size=32000,
                        num_blocks=6,
                        hidden_size=512,
                        num_heads=8)
    model = GPT2Answer(config)

    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size())
    #     print(model.state_dict()[param_tensor])

    model = torch.load(f"./results/train_pytorch/model_full.pt",weights_only=False)
    # model.load_state_dict(torch.load(f"./results/train_pytorch/model.pt"))
    # model.eval()
    model = model.to("cuda")

    # Print model's state_dict
    print("Model's state_dict:")
    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size())
    #     print(model.state_dict()[param_tensor])
    generate_and_print_sample(
        model, tokenizer, device, "富士山は、"
    )
    