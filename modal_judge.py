"""
Judge scoring on Modal. Single forward pass per prompt; the rating is read from the
logits over the tokens "1".."5" at the answer position -- no generation, no parsing,
no rating-position off-by-one.

Two readouts come free from the same pass (SPEC-H3-provenance.md 5):
  r1_argmax  -- the highest-probability rating token
  r2_ev      -- probability-weighted expected value, sum_r r * P(r), the G-Eval score

`rating_mass` is the diagnostic: total probability the model puts on the five digits
at that position. If it is low the prompt is not eliciting a bare digit and the scores
are renormalised noise -- the smoke test checks this before you spend real GPU time.

    modal run modal_judge.py --smoke          # ~1 min, 0.5B model, 8 prompts
    modal run modal_judge.py                  # full run
    modal run modal_judge.py --limit 400      # cheap subsample
"""
import modal

app = modal.App("pi-judge")

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0",
                      "numpy", "huggingface_hub[hf_transfer]")
         .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))

cache = modal.Volume.from_name("pi-judge-hf-cache", create_if_missing=True)

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FULL_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# The scale ladder. One family, six sizes, so capability is the only thing varying.
LADDER = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
          "Qwen/Qwen2.5-3B-Instruct",   "Qwen/Qwen2.5-7B-Instruct",
          "Qwen/Qwen2.5-14B-Instruct",  "Qwen/Qwen2.5-32B-Instruct"]

# bf16 weights vs card memory. gpu= is fixed at decoration time, so rather than risk
# .with_options() across Modal versions we declare one function per tier.
def gpu_tier(model_name):
    b = model_name.split("-")[1].replace("B", "")
    try:
        n = float(b)
    except ValueError:
        n = 7.0
    return "a10g" if n <= 8 else ("a100" if n <= 16 else "big")

def batch_for(model_name):
    t = gpu_tier(model_name)
    return {"a10g": 16, "a100": 16, "big": 8}[t]

_LOADED = {}


def _score(job: dict) -> list:
    """job = {model, chats: [messages], answer_prefix}. Returns one dict per chat."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = job["model"]
    if model_name not in _LOADED:                      # persists across calls in a container
        # --ladder reuses one container across rungs. Free the previous model first or
        # the weights accumulate until the card OOMs partway up the ladder.
        if _LOADED:
            import gc
            for k in list(_LOADED):
                del _LOADED[k]
            gc.collect()
            torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(model_name)
        tok.padding_side = "left"                      # last position must be the real last token
        tok.truncation_side = "left"                   # if we ever truncate, drop the START of the
                                                       # article -- never the rubric or the answer
                                                       # position, which live at the end
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda")
        mdl.eval()

        # Resolve the five rating tokens. Try bare and space-prefixed; require single tokens.
        ids, variant = None, None
        for pre in ("", " "):
            cand = [tok.encode(f"{pre}{d}", add_special_tokens=False) for d in range(1, 6)]
            if all(len(c) == 1 for c in cand):
                ids, variant = [c[0] for c in cand], repr(pre)
                break
        if ids is None:
            raise RuntimeError(f"{model_name}: digits 1-5 are not single tokens; readout invalid")
        _LOADED[model_name] = (tok, mdl, ids, variant)

    tok, mdl, rating_ids, variant = _LOADED[model_name]
    prefix = job.get("answer_prefix", "")

    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) + prefix
             for c in job["chats"]]
    MAX_LEN = 4096
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=MAX_LEN).to("cuda")
    # A sequence at the cap means content was dropped. With left truncation that is the
    # article's opening, which is survivable -- but it must never be silent.
    n_truncated = int((enc["attention_mask"].sum(dim=1) >= MAX_LEN).sum().item())

    with torch.no_grad():
        # Only the final position is ever read, so have lm_head project just that one.
        # Without this, logits are (batch x seq_len x 151936) -- tens of GB and an OOM.
        # The kwarg was renamed across transformers releases; fall back in order.
        try:
            out = mdl(**enc, logits_to_keep=1)
        except TypeError:
            try:
                out = mdl(**enc, num_logits_to_keep=1)
            except TypeError:
                out = mdl(**enc)                       # last resort: full logits
        logits = out.logits[:, -1, :].float()          # correct for both shapes
    probs = torch.softmax(logits, dim=-1)
    rp = probs[:, rating_ids]                          # (batch, 5)
    mass = rp.sum(dim=-1)                              # how much belief is on a bare digit
    norm = rp / rp.sum(dim=-1, keepdim=True)
    vals = torch.arange(1, 6, device=norm.device, dtype=norm.dtype)

    out = []
    for i in range(len(texts)):
        out.append(dict(
            r1_argmax=int(norm[i].argmax().item()) + 1,
            r2_ev=float((norm[i] * vals).sum().item()),
            rating_mass=float(mass[i].item()),
            probs=[float(x) for x in norm[i].tolist()],
            token_variant=variant,
            n_truncated_in_batch=n_truncated,
        ))
    return out


_FN = dict(image=image, volumes={"/cache": cache}, timeout=7200,
           retries=1, max_containers=8)


@app.function(gpu="A10G", **_FN)
def score_a10g(job: dict) -> list:
    return _score(job)


@app.function(gpu="A100-40GB", **_FN)
def score_a100(job: dict) -> list:
    return _score(job)


# A100-80GB rather than H100: the 32B rung needs ~64GB in bf16 and Modal gates H100
# behind a payment method regardless of credit balance. If you do add a card, H100 is
# actually CHEAPER here (~$3.49 vs ~$4.68) because it is ~2.5x faster for 1.6x the rate
# -- just change this one string to "H100".
@app.function(gpu="A100-80GB", **_FN)
def score_big(job: dict) -> list:
    return _score(job)


def _fn_for(model_name):
    return {"a10g": score_a10g, "a100": score_a100, "big": score_big}[gpu_tier(model_name)]


def _batches(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


@app.local_entrypoint()
def main(smoke: bool = False, ladder: bool = False, limit: int = 0,
         batch_size: int = 0, model: str = "", answer_prefix: str = "",
         skip_existing: bool = True):
    import sys, os, itertools
    import pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    from pi_judge.data.summeval import load_texts, DIMENSIONS
    from pi_judge.judges.prompts import build_chat

    SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"
    texts = load_texts(SRC)
    dims = ["coherence"] if smoke else DIMENSIONS
    if smoke:
        texts = texts.head(8)
    elif limit:
        texts = texts.head(limit)

    if ladder:
        models = LADDER
    elif model:
        models = [model]
    else:
        models = [SMOKE_MODEL if smoke else FULL_MODEL]

    rows = [(r.item_id, r.cluster_id, r.system_id, d, r.prompt_text, r.response_text)
            for r in texts.itertuples() for d in dims]
    chats = [build_chat(d, art, summ) for _, _, _, d, art, summ in rows]
    os.makedirs("results/judge", exist_ok=True)

    for mi, mdl_name in enumerate(models, 1):
        slug_pre = mdl_name.split("/")[-1].replace("-Instruct", "").replace(".", "")
        suffix_pre = "_smoke" if smoke else (f"_n{limit}" if limit else "")
        done_path = f"results/judge/summeval_scores_{slug_pre}{suffix_pre}.csv"
        if skip_existing and os.path.exists(done_path):
            print(f"\n[{mi}/{len(models)}] {mdl_name}  SKIPPED (already have {done_path})")
            continue
        bs = batch_size or batch_for(mdl_name)
        fn = _fn_for(mdl_name)
        print(f"\n[{mi}/{len(models)}] {mdl_name}  gpu={gpu_tier(mdl_name)}  "
              f"batch={bs}  prompts={len(chats)}")

        jobs = [dict(model=mdl_name, chats=list(b), answer_prefix=answer_prefix)
                for b in _batches(chats, bs)]
        # .map preserves input order, which the zip below depends on.
        results = list(itertools.chain.from_iterable(fn.map(jobs)))
        assert len(results) == len(rows), f"got {len(results)} results for {len(rows)} prompts"

        df = pd.DataFrame([
            dict(item_id=r[0], cluster_id=r[1], system_id=r[2], dimension=r[3],
                 judge=mdl_name, **{k: v for k, v in res.items() if k != "probs"})
            for r, res in zip(rows, results)])

        assert df.r1_argmax.between(1, 5).all(), "argmax outside 1-5"
        assert df.r2_ev.between(1, 5).all(), "EV outside 1-5"
        assert df[["r1_argmax", "r2_ev"]].notna().all().all(), "NaN in scores"
        n_trunc = int(df.n_truncated_in_batch.sum())
        if n_trunc:
            print(f"  NOTE: {n_trunc} sequences hit the 4096-token cap; article opening "
                  f"dropped (left truncation), rubric and answer position intact.")

        lo = float(df.rating_mass.quantile(0.10))
        print(f"  rating_mass p10={lo:.4f} median={df.rating_mass.median():.4f} | "
              f"r1 values {sorted(df.r1_argmax.unique())} | r2 "
              f"{df.r2_ev.min():.2f}-{df.r2_ev.max():.2f}")
        if lo < 0.10:
            print("  WARNING: little probability mass on the digit tokens -- rerun with "
                  "--answer-prefix 'Rating: ' before trusting these numbers.")
        if df.r1_argmax.nunique() == 1:
            print("  WARNING: identical rating on every prompt. Expected from the 0.5B rung, "
                  "disqualifying above it.")

        slug = mdl_name.split("/")[-1].replace("-Instruct", "").replace(".", "")
        suffix = "_smoke" if smoke else (f"_n{limit}" if limit else "")
        out = f"results/judge/summeval_scores_{slug}{suffix}.csv"
        df.to_csv(out, index=False)
        # keep the canonical filename pointing at the headline judge
        if mdl_name == FULL_MODEL and not smoke and not limit:
            df.to_csv("results/judge/summeval_scores.csv", index=False)
        print(f"  wrote {out}  ({len(df)} rows)")
