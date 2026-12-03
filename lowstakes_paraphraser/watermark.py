"""Kirchenbauer-style green-list statistical watermark generator and z-score detector."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class WatermarkScore:
    z_score: float
    num_tokens: int
    num_green: int
    green_fraction: float
    gamma: float


class KirchenbauerWatermarker:
    """Green-list logit-bias watermarker and z-score detector (Kirchenbauer et al., 2023)."""

    def __init__(
        self,
        model: AutoModelForCausalLM | None = None,
        tokenizer: AutoTokenizer | None = None,
        model_id: str = "gpt2",
        gamma: float = 0.25,
        delta: float = 2.0,
        hash_key: int = 15485863,
        device: str = "cpu",
    ) -> None:
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.device = torch.device(device)
        if tokenizer is not None and model is not None:
            self.tokenizer = tokenizer
            self.model = model
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
            self.model.eval()
        self.vocab_size = int(self.model.config.vocab_size)
        self._green_cache: dict[int, set[int]] = {}

    def _seed_for_token(self, prev_token_id: int) -> int:
        payload = f"{self.hash_key}:{prev_token_id}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big") % (2**31 - 1)

    def _green_set(self, prev_token_id: int) -> set[int]:
        cached = self._green_cache.get(prev_token_id)
        if cached is not None:
            return cached
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self._seed_for_token(prev_token_id))
        perm = torch.randperm(self.vocab_size, generator=gen)
        green_size = int(self.vocab_size * self.gamma)
        gset = set(perm[:green_size].tolist())
        self._green_cache[prev_token_id] = gset
        return gset

    def detect(self, text: str) -> WatermarkScore:
        """Compute Kirchenbauer z-score for `text`."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            return WatermarkScore(
                z_score=0.0,
                num_tokens=0,
                num_green=0,
                green_fraction=0.0,
                gamma=self.gamma,
            )

        num_tokens = len(ids) - 1
        num_green = 0
        for i in range(1, len(ids)):
            if ids[i] in self._green_set(ids[i - 1]):
                num_green += 1

        denom = math.sqrt(num_tokens * self.gamma * (1.0 - self.gamma))
        z = (num_green - self.gamma * num_tokens) / denom if denom > 0 else 0.0
        return WatermarkScore(
            z_score=z,
            num_tokens=num_tokens,
            num_green=num_green,
            green_fraction=num_green / num_tokens,
            gamma=self.gamma,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 110,
        temperature: float = 0.85,
        top_p: float = 0.92,
        seed: int = 42,
        return_only_continuation: bool = False,
    ) -> str:
        """Generate a watermarked continuation for `prompt` using green-list logit bias."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_len = input_ids.shape[1]
        generated = input_ids.clone()
        past_key_values = None

        for step in range(max_new_tokens):
            if past_key_values is None:
                outputs = self.model(input_ids=generated, use_cache=True)
            else:
                outputs = self.model(
                    input_ids=generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[0, -1, :].float().cpu()

            prev_tok = int(generated[0, -1].item())
            green_ids = list(self._green_set(prev_tok))
            logits[green_ids] += self.delta

            # Light repetition penalty on recent window to keep prose natural
            recent = set(generated[0, -32:].tolist())
            for tok_id in recent:
                if logits[tok_id] > 0:
                    logits[tok_id] /= 1.15
                else:
                    logits[tok_id] *= 1.15

            logits = logits / max(temperature, 1e-4)
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            cutoff = cum_probs > top_p
            cutoff[1:] = cutoff[:-1].clone()
            cutoff[0] = False
            sorted_logits[cutoff] = -float("inf")
            filtered_probs = torch.softmax(sorted_logits, dim=-1)

            next_sorted_idx = torch.multinomial(filtered_probs, num_samples=1, generator=gen)
            next_tok = sorted_indices[next_sorted_idx].to(self.device).unsqueeze(0)
            generated = torch.cat([generated, next_tok], dim=-1)

            if next_tok.item() == self.tokenizer.eos_token_id:
                break

        out_ids = generated[0][prompt_len:] if return_only_continuation else generated[0]
        full_text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        # Trim to the last complete sentence boundary so prose is clean
        min_end = 20 if return_only_continuation else len(prompt)
        last_end = max(full_text.rfind("."), full_text.rfind("!"), full_text.rfind("?"))
        if last_end > min_end:
            full_text = full_text[: last_end + 1]
        return " ".join(full_text.split())


@dataclass(frozen=True)
class SynthIDScore:
    mean_g: float  # Expected 0.500 for unwatermarked text; > 0.500 for watermarked text
    z_score: float  # Standardized z-score of mean_g above 0.500
    num_scored_tokens: int
    num_layers: int
    ngram_len: int


class SynthIDTextWatermarker:
    """Google DeepMind SynthID-Text Tournament Sampling watermarker & detector (Dathathri et al., Nature 2024).

    Implements Algorithm 2 (m-layer Tournament sampling with Bernoulli(0.5) g-values) and
    Algorithm 3 (H-token sliding-window random seed generator with K=1 repeated context masking).
    """

    def __init__(
        self,
        model: AutoModelForCausalLM | None = None,
        tokenizer: AutoTokenizer | None = None,
        model_id: str = "gpt2",
        num_layers: int = 30,
        ngram_len: int = 4,  # H = 4 tokens context window (Nature 2024 default)
        num_competitors: int = 2,  # N = 2 is single-token non-distortionary
        secret_key: int = 20241023,
        device: str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.ngram_len = ngram_len
        self.num_competitors = num_competitors
        self.secret_key = secret_key
        self.device = torch.device(device)
        if tokenizer is not None and model is not None:
            self.tokenizer = tokenizer
            self.model = model
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
            self.model.eval()

    def _context_seed(self, context_tokens: tuple[int, ...]) -> bytes:
        payload = f"{self.secret_key}:{','.join(map(str, context_tokens))}".encode("utf-8")
        return hashlib.sha256(payload).digest()

    def _g_values_for_token(self, token_id: int, ctx_seed: bytes) -> list[int]:
        """Compute m independent Bernoulli(0.5) g-values for (token_id, ctx_seed)."""
        # SHA-256 gives 256 bits -> supports up to 256 layers in a single hash call!
        digest = hashlib.sha256(ctx_seed + token_id.to_bytes(4, "big", signed=False)).digest()
        bits = int.from_bytes(digest, "big")
        return [(bits >> layer) & 1 for layer in range(self.num_layers)]

    def _tournament_sample(
        self,
        probs: torch.Tensor,
        ctx_seed: bytes,
        gen: torch.Generator,
    ) -> int:
        """Exact vectorized m-layer Tournament sampling (Algorithm 2, Nature 2024)."""
        # For N=2, m=30, we use the exact analytical probability recursion from
        # Supplementary Info Section E (vectorized tournament sampling):
        # At each layer l, p^(l)(x) = p^(l-1)(x) * (1 + (2*g_l(x) - 1) * (1 - sum_{y: g_l(y)=g_l(x)} p^(l-1)(y)))
        # Equivalently for Bernoulli(0.5) g in {0,1} with N=2 competitors:
        # P(win | g=1) = p1 * (2 - p1), P(win | g=0) = p0 * p0 = (1 - p1)^2
        # where p1 = sum_{x: g_l(x)=1} p(x).
        # This is 100% mathematically identical to drawing 2^30 samples, in O(|top_k| * m) time!
        nonzero_idx = (probs > 1e-9).nonzero(as_tuple=True)[0]
        if len(nonzero_idx) <= 1:
            return int(probs.argmax().item())

        cand_ids = nonzero_idx.tolist()
        p = probs[nonzero_idx].double()
        p = p / p.sum()

        # Precompute g-values matrix: shape (num_cands, m)
        g_mat = torch.tensor(
            [self._g_values_for_token(tid, ctx_seed) for tid in cand_ids],
            dtype=torch.float64,
        )
        for layer in range(self.num_layers):
            g_l = g_mat[:, layer]
            p1 = float((p * g_l).sum().item())
            if p1 <= 0.0 or p1 >= 1.0:
                continue
            # Exact N=2 tournament layer transition:
            # Winner has g=1 if at least one of 2 draws has g=1 (prob 1 - (1-p1)^2 = p1*(2-p1)),
            # distributed proportionally to p among g=1 tokens -> multiplier = (2 - p1).
            # Winner has g=0 only if both draws have g=0 (prob (1-p1)^2),
            # distributed proportionally to p among g=0 tokens -> multiplier = (1 - p1).
            mult = torch.where(g_l > 0.5, 2.0 - p1, 1.0 - p1)
            p = p * mult
            s = float(p.sum().item())
            if s > 0:
                p = p / s

        chosen_local = int(torch.multinomial(p.float(), num_samples=1, generator=gen).item())
        return cand_ids[chosen_local]

    def detect(self, text: str) -> SynthIDScore:
        """Compute SynthID-Text mean g-score and z-score (with K=1 repeated context masking)."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= self.ngram_len:
            return SynthIDScore(
                mean_g=0.5,
                z_score=0.0,
                num_scored_tokens=0,
                num_layers=self.num_layers,
                ngram_len=self.ngram_len,
            )

        seen_contexts: set[tuple[int, ...]] = set()
        total_g = 0
        num_scored = 0
        for t in range(self.ngram_len, len(ids)):
            ctx = tuple(ids[t - self.ngram_len : t])
            if ctx in seen_contexts:
                continue
            seen_contexts.add(ctx)
            ctx_seed = self._context_seed(ctx)
            g_vals = self._g_values_for_token(ids[t], ctx_seed)
            total_g += sum(g_vals)
            num_scored += 1

        if num_scored == 0:
            return SynthIDScore(0.5, 0.0, 0, self.num_layers, self.ngram_len)

        n_obs = num_scored * self.num_layers
        mean_g = total_g / n_obs
        # Under H0 (unwatermarked), each g_l(x_t, r_t) ~ i.i.d. Bernoulli(0.5), var = 0.25
        se = math.sqrt(0.25 / n_obs)
        z = (mean_g - 0.5) / se if se > 0 else 0.0
        return SynthIDScore(
            mean_g=mean_g,
            z_score=z,
            num_scored_tokens=num_scored,
            num_layers=self.num_layers,
            ngram_len=self.ngram_len,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 130,
        temperature: float = 0.85,
        top_k: int = 100,
        seed: int = 42,
        return_only_continuation: bool = False,
    ) -> str:
        """Generate a SynthID-Text watermarked response using Algorithm 2 + Algorithm 3."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_len = input_ids.shape[1]
        generated = input_ids.clone()
        past_key_values = None
        seen_contexts: set[tuple[int, ...]] = set()

        for _ in range(max_new_tokens):
            if past_key_values is None:
                outputs = self.model(input_ids=generated, use_cache=True)
            else:
                outputs = self.model(
                    input_ids=generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[0, -1, :].float().cpu() / max(temperature, 1e-4)

            if top_k > 0 and top_k < logits.shape[-1]:
                vals, idxs = torch.topk(logits, k=top_k)
                filtered = torch.full_like(logits, -float("inf"))
                filtered[idxs] = vals
                logits = filtered

            probs = torch.softmax(logits, dim=-1)
            seq_list = generated[0].tolist()
            if len(seq_list) >= self.ngram_len:
                ctx = tuple(seq_list[-self.ngram_len :])
            else:
                ctx = None

            if ctx is not None and ctx not in seen_contexts:
                seen_contexts.add(ctx)
                next_tok_id = self._tournament_sample(probs, self._context_seed(ctx), gen)
            else:
                next_tok_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

            next_tok = torch.tensor([[next_tok_id]], device=self.device)
            generated = torch.cat([generated, next_tok], dim=-1)
            if next_tok_id == self.tokenizer.eos_token_id:
                break

        out_ids = generated[0][prompt_len:] if return_only_continuation else generated[0]
        full_text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        min_end = 20 if return_only_continuation else len(prompt)
        last_end = max(full_text.rfind("."), full_text.rfind("!"), full_text.rfind("?"))
        if last_end > min_end:
            full_text = full_text[: last_end + 1]
        return " ".join(full_text.split())
