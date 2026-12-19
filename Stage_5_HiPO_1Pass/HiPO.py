import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Order of the segments in a response, of the stage weights, and of the returned loss components.
COMPONENTS = ("Rq", "Mt", "Ra")


class HierarchicalPreferenceOptimization:
    """DPO on the full response plus DPO on each of its segments (Rq, Mt, Ra)."""

    def __init__(self, BETA, PROMPT_TEMPLATE, DEVICE='cuda', MAX_LEN=2048, PARAM_DTYPE=torch.float32):
        self.beta = BETA
        self.prompt_template = PROMPT_TEMPLATE  # must contain {query}; same string as at evaluation
        self.device = DEVICE
        self.max_len = MAX_LEN
        self.param_dtype = PARAM_DTYPE
        # bfloat16 maths on GPU; float32 on CPU, where most CPUs only emulate bfloat16 and run it far slower
        self.compute_dtype = torch.bfloat16 if torch.device(DEVICE).type == 'cuda' else torch.float32

    # ---------- models ----------

    def load_reference(self, MODEL_NAME):
        """Load the tokenizer and the frozen reference model. Needed once per run."""
        self.model_name = MODEL_NAME
        self.load_tokenizer(MODEL_NAME)
        self.ref_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=self.compute_dtype).to(self.device)
        self.ref_model.eval()
        self.ref_model.requires_grad_(False)

    def load_tokenizer(self, MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def reset_policy(self, lr):
        """(Re)start the policy from the base model with a fresh optimizer."""
        self.policy_model = self.policy_optimizer = None  # free the old one before loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.policy_model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=self.param_dtype).to(self.device)
        self.policy_model.config.use_cache = False
        self.policy_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.policy_model.train()
        self.policy_optimizer = torch.optim.AdamW(self.policy_model.parameters(), lr=lr)

    def set_lr(self, lr):
        for group in self.policy_optimizer.param_groups:
            group['lr'] = lr

    # ---------- data ----------

    def encode(self, query, segments):
        """Tokenize prompt + response once and label every response token with its segment.

        The response is written "Rq: ...\nMt: ...\nRa: ...", the format the prompt asks for, so
        training does not teach the model to drop the labels the evaluation reads the answer from.

        Returns input_ids, response_mask and component (0 = prompt, label, line break or EOS,
        1..3 = index into COMPONENTS + 1). Labels are identical in chosen and rejected, so they only
        enter the full-response term, where they cancel out in DPO.
        """
        prompt_ids = self.tokenizer(self.prompt_template.format(query=query))['input_ids']

        text, bounds = "", []
        for label, segment in zip(COMPONENTS, segments):
            text += f"\n{label}: "
            bounds.append((len(text), len(text) + len(segment)))
            text += segment
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)

        component = []
        for start, end in encoded['offset_mapping']:
            owner = next((i + 1 for i, (s, e) in enumerate(bounds) if start < e and end > s), 0)
            component.append(owner)

        # EOS is part of the full response, so the model is trained to stop
        response_ids = encoded['input_ids'] + [self.tokenizer.eos_token_id]
        return {
            "input_ids": prompt_ids + response_ids,
            "response_mask": [0] * len(prompt_ids) + [1] * len(response_ids),
            "component": [0] * len(prompt_ids) + component + [0],
        }

    def encode_pair(self, entry):
        """Encode a dataset row into chosen/rejected, or None if either exceeds max_len."""
        pair = {
            side: self.encode(entry['query'], [entry[f'{c}_{suffix}'] for c in COMPONENTS])
            for side, suffix in (("chosen", "a"), ("rejected", "b"))
        }
        if max(len(seq['input_ids']) for seq in pair.values()) > self.max_len:
            return None
        return pair

    def collate_fn(self, batch):
        return {side: self._pad([pair[side] for pair in batch]) for side in ("chosen", "rejected")}

    def _pad(self, sequences):
        longest = max(len(seq['input_ids']) for seq in sequences)

        def stack(key, fill):
            return torch.tensor([seq[key] + [fill] * (longest - len(seq[key])) for seq in sequences], device=self.device)

        lengths = torch.tensor([[len(seq['input_ids'])] for seq in sequences], device=self.device)
        return {
            "input_ids": stack('input_ids', self.tokenizer.pad_token_id),
            # built from lengths, because the pad token can also be the EOS token
            "attention_mask": (torch.arange(longest, device=self.device) < lengths).long(),
            "response_mask": stack('response_mask', 0).bool(),
            "component": stack('component', 0),
        }

    # ---------- losses ----------

    def compute_log_probs(self, model, seq, grad=True):
        """Summed log-probs per sequence: [Rq, Mt, Ra, full response], shape (4, batch)."""
        use_bf16 = self.compute_dtype == torch.bfloat16
        with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=seq['input_ids'], attention_mask=seq['attention_mask'], use_cache=False).logits

        # logits at position t predict token t+1
        mask = seq['response_mask'][:, 1:]
        labels = seq['input_ids'][:, 1:]
        component = seq['component'][:, 1:]
        # float32 is required: a bfloat16 sum of ~500 nats is only accurate to about 2 nats
        token_log_probs = torch.zeros(labels.shape, dtype=torch.float32, device=labels.device)
        token_log_probs[mask] = -F.cross_entropy(logits[:, :-1][mask].float(), labels[mask], reduction='none')

        spans = [(token_log_probs * (component == i + 1)).sum(dim=1) for i in range(len(COMPONENTS))]
        return torch.stack(spans + [token_log_probs.sum(dim=1)])

    def hipo_loss(self, batch, weights, grad=True):
        """weights: [w_Rq, w_Mt, w_Ra, w_full]. Returns (loss, per-component losses of shape (4,))."""
        advantage = {}
        for side in ("chosen", "rejected"):
            reference = self.compute_log_probs(self.ref_model, batch[side], grad=False)
            advantage[side] = self.compute_log_probs(self.policy_model, batch[side], grad=grad) - reference

        component_losses = -F.logsigmoid(self.beta * (advantage["chosen"] - advantage["rejected"])).mean(dim=1)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=component_losses.device)
        return (weights * component_losses).sum(), component_losses.detach()

    def sft_loss(self, batch, grad=True):
        """Mean per-token negative log-likelihood of the chosen response."""
        chosen = batch["chosen"]
        return -self.compute_log_probs(self.policy_model, chosen, grad=grad)[-1].sum() / chosen["response_mask"].sum()
