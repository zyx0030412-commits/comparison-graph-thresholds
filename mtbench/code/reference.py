"""Deterministic full-forward reference and actual-policy sequence scoring."""
import torch
from types import MethodType
from transformers import AutoModelForCausalLM, AutoTokenizer

WIDTH = 384
CHUNK = 4


def row_linear(module, x):
    # cuBLAS can select a different GEMM reduction when batch and time are
    # flattened together. Keep GEMM dimensions per sequence independent of N.
    linear = torch.nn.functional.linear
    if x.ndim == 3:
        return torch.stack([linear(row, module.weight, module.bias) for row in x])
    return linear(x, module.weight, module.bias)


def load_model(dtype=torch.float32):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained("data/model", local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        "data/model", torch_dtype=dtype, attn_implementation="eager",
        local_files_only=True).to("cuda").eval()
    if dtype == torch.float32:
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.forward = MethodType(row_linear, layer)
    return tokenizer, model


def forward_rows(model, prompt, completions, pad):
    """Fixed 384 positions. Use 128 completion predictions, including any EOS."""
    if not prompt or len(prompt)>256 or any(not c or len(c)>128 for c in completions):
        raise ValueError("Sequence length outside registered limits")
    rows = [prompt + c for c in completions]
    ids = torch.tensor([r + [pad]*(WIDTH-len(r)) for r in rows], device="cuda")
    pos = torch.arange(WIDTH, device="cuda")
    lengths = torch.tensor([len(c) for c in completions], device="cuda")
    mask = pos[None, :] < (len(prompt) + lengths[:, None])
    hidden = model.model(input_ids=ids, attention_mask=mask.long(),
                         position_ids=pos[None,:].expand_as(ids),
                         use_cache=False).last_hidden_state
    begin = len(prompt)
    keep = torch.arange(128,device="cuda")[None,:] < lengths[:,None]
    # Keep the vocab projection's GEMM shape fixed, then gather response tokens.
    logits = model.lm_head(hidden)[:,begin-1:begin+127].contiguous().float()
    target = ids[:,begin:begin+128]
    token_lp = logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1)
    lp = (token_lp.double()*keep).sum(1)
    mean = ((hidden[:,begin:begin+128].double()*keep[:,:,None]).sum(1)
            / lengths[:,None]).float()
    return lp, mean


def score(model, prompt, completions, pad):
    return forward_rows(model, prompt, completions, pad)
