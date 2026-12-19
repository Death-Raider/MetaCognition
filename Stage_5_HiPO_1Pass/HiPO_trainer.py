import json
import os

# before torch: lets the CUDA allocator reuse fragmented blocks (an OOM on an H200 had 11.6 GiB reserved but unused)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ConfigSchema import ConfigSchema
from logger import logger
from semi_automated_dataset_creation.latex_repair import repair_latex
from Stage_5_HiPO_1Pass.HiPO import COMPONENTS, HierarchicalPreferenceOptimization

ROOT = Path(__file__).resolve().parents[1]
PATH_CONFIG = ROOT / 'config.cfg'
PATH_DATASET = ROOT / 'semi_automated_dataset_creation/processed_decomposed_dataset.jsonl'
PATH_PROMPT_INSTRUCTION = ROOT / 'Stage_5_HiPO_1Pass/instructions/instruction_few_shot.txt'
PATH_CHECKPOINTS = ROOT / 'checkpoints'

METHODS = ('sequential', 'individual', 'sft')


@dataclass
class Stage:
    """One training run: segment weights, learning rate and epochs. SFT ignores the weights."""
    name: str
    rq: float = 0.0
    mt: float = 0.0
    ra: float = 0.0
    full: float = 0.0
    lr: float = 1e-6
    epochs: int = 5

    @property
    def weights(self):
        return [self.rq, self.mt, self.ra, self.full]


def load_dataset_rows(path=PATH_DATASET, limit=0):
    with open(path, 'r', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    rows = rows[:limit] if limit else rows
    segments = [f'{c}_{side}' for c in COMPONENTS for side in 'ab']
    return [row | {key: repair_latex(row[key]) for key in segments} for row in rows]


def init():
    """Load config, tokenizer, reference model and data. Returns (config, hipo, loader, holdout).

    holdout: HOLDOUT pairs never trained on (None if HOLDOUT = 0). The rows are shuffled with SEED first (the
    file's order drifts, e.g. less maths notation early on), then the first DATA_LIMIT train and the next
    HOLDOUT are held out, so the training set is the same with or without them.
    """
    config = ConfigSchema()
    config.from_file(PATH_CONFIG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Config loaded: {config} | device: {device}")
    torch.manual_seed(config.seed)

    hipo = HierarchicalPreferenceOptimization(
        BETA=config.beta,
        PROMPT_TEMPLATE=PATH_PROMPT_INSTRUCTION.read_text(encoding='utf-8').strip(),
        DEVICE=device,
        MAX_LEN=config.max_len,
        PARAM_DTYPE=getattr(torch, config.param_dtype),
        STEP_IN_BACKWARD=bool(config.step_in_backward),
        CHAT_TEMPLATE=bool(config.chat_template),
    )
    hipo.load_reference(config.model_name)

    rows = load_dataset_rows()
    random.Random(config.seed).shuffle(rows)
    n_train = config.data_limit or len(rows) - config.holdout
    if n_train + config.holdout > len(rows):
        raise ValueError(f"DATA_LIMIT + HOLDOUT is more than the {len(rows)} rows in the dataset")
    train_rows, held_rows = rows[:n_train], rows[n_train:n_train + config.holdout]

    def encode(rows, desc):
        pairs = [pair for pair in (hipo.encode_pair(row) for row in tqdm(rows, desc=desc)) if pair]
        logger.info(f"{len(pairs)} {desc.lower()} pairs ({len(rows) - len(pairs)} dropped: longer than {config.max_len} tokens)")
        return pairs

    train_pairs = encode(train_rows, "Training")
    loader = DataLoader(train_pairs, batch_size=config.batch_size, shuffle=True,
                        collate_fn=hipo.collate_fn, generator=torch.Generator().manual_seed(config.seed))
    held_pairs = encode(held_rows, "Held-out") if held_rows else []
    if config.cache_reference:
        hipo.cache_reference(train_pairs + held_pairs, config.batch_size)
    holdout = DataLoader(held_pairs, batch_size=config.batch_size, collate_fn=hipo.collate_fn) if held_pairs else None
    return config, hipo, loader, holdout


def trained_elsewhere(method: str) -> bool:
    """True if checkpoints/<method>/ELSEWHERE exists: another pod trains this method, so a runner here exits.
    (The pipeline of a pod that is already running can't be given new arguments; its runners read this.)"""
    flag = PATH_CHECKPOINTS / method / "ELSEWHERE"
    if flag.exists():
        logger.info(f"{method}: trained elsewhere ({flag.read_text(encoding='utf-8').strip()}); nothing to do here")
    return flag.exists()


def holdout_loss(hipo: HierarchicalPreferenceOptimization, holdout: DataLoader, stage: Stage, method: str):
    """Loss on pairs the model never trains on: (loss, per-component losses). A training loss that keeps
    falling while this one rises means the model is memorising the training pairs."""
    hipo.policy_model.eval()
    total, components = 0.0, torch.zeros(4, device=hipo.device)
    for batch in tqdm(holdout, desc="held-out", leave=False):
        if method == 'sft':
            loss = hipo.sft_loss(batch, grad=False)
        else:
            loss, batch_components = hipo.hipo_loss(batch, stage.weights, grad=False)
            components += batch_components
        total += loss.item()
    hipo.policy_model.train()
    return total / len(holdout), (components / len(holdout)).tolist()


def training(stages: list[Stage], hipo: HierarchicalPreferenceOptimization, loader: DataLoader,
             method: str = 'sequential', save: bool = True, callbacks: dict | None = None,
             holdout: DataLoader | None = None, early_stop: int = 0):
    """Train through the stages and return one history record per epoch.

    sequential: each stage continues from the previous one.
    individual / sft: each stage starts again from the base model.
    callbacks: 'batch'(model, tokenizer, loss, components), 'epoch'(same), 'set'(model, tokenizer).
    holdout: if given, its loss is added to every epoch's record (see holdout_loss).
    early_stop: with a holdout, end a stage once its held-out loss has not improved for this many epochs, and
        keep (save, and continue the sequential run from) the epoch with the lowest held-out loss, weights and
        optimizer state both. 0 = run every epoch and keep the last. The kept epoch is marked "kept" in history.
    HIPO_SKIP_STAGES (environment, comma-separated "<n>-<name>"): individual / sft stages already finished
    elsewhere, e.g. by a pod that was stopped. They are skipped and history.json keeps their records.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    callbacks = callbacks or {}
    out_dir = PATH_CHECKPOINTS / method
    skip = set(filter(None, os.environ.get("HIPO_SKIP_STAGES", "").split(",")))
    resume = None  # sequential: continue from the last finished stage's checkpoint (with a fresh optimizer)
    if method == 'sequential' and skip:
        done = [f"{i}-{s.name}" for i, s in enumerate(stages) if f"{i}-{s.name}" in skip]
        prefix = [f"{i}-{s.name}" for i, s in enumerate(stages)][:len(done)]
        if done != prefix or not (out_dir / done[-1]).exists():
            logger.info(f"sequential: can't resume from {done} (need the first stages and the last one's folder); starting over")
            skip = set()
        else:
            resume = out_dir / done[-1]
    history = []
    if skip and (out_dir / 'history.json').exists():
        history = [r for r in json.loads((out_dir / 'history.json').read_text(encoding='utf-8'))
                   if f"{r['stage']}-{r['name']}" in skip]

    for index, stage in enumerate(stages):
        if f"{index}-{stage.name}" in skip:
            logger.info(f"Stage {index + 1}/{len(stages)} ({method}): {stage.name} already done, skipping")
            continue
        logger.info(f"Stage {index + 1}/{len(stages)} ({method}): {stage}")
        if resume is not None:
            logger.info(f"sequential: resuming from {resume}")
            hipo.reset_policy(stage.lr, path=str(resume))
            resume = None
        elif index == 0 or method != 'sequential':
            hipo.reset_policy(stage.lr)
        hipo.set_lr(stage.lr)
        best = None  # (held-out loss, epoch, snapshot or None if that epoch's weights are the current ones)
        stage_start = len(history)

        for epoch in range(stage.epochs):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            total_loss, total_components = 0.0, torch.zeros(4, device=hipo.device)
            progress = tqdm(loader, desc=f"{stage.name} epoch {epoch + 1}/{stage.epochs}")
            for batch in progress:
                hipo.zero_grad()
                if method == 'sft':
                    loss, components = hipo.sft_loss(batch), torch.zeros(4, device=hipo.device)
                else:
                    loss, components = hipo.hipo_loss(batch, stage.weights)
                loss.backward()
                hipo.optimizer_step()

                total_loss += loss.item()
                total_components += components
                progress.set_postfix(loss=f"{loss.item():.4f}")
                if 'batch' in callbacks:
                    callbacks['batch'](hipo.policy_model, hipo.tokenizer, loss.item(), components.tolist())

            record = {
                "stage": index, **asdict(stage), "epoch": epoch + 1, "loss": total_loss / len(loader),
                "component_losses": dict(zip((*COMPONENTS, "full"), (total_components / len(loader)).tolist())),
            }
            if holdout is not None:
                loss, components = holdout_loss(hipo, holdout, stage, method)
                record["holdout_loss"] = loss
                record["holdout_component_losses"] = dict(zip((*COMPONENTS, "full"), components))
            if torch.cuda.is_available():
                record["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
            history.append(record)
            logger.info(f"Epoch {epoch + 1} loss: {record['loss']:.4f} components: {record['component_losses']}"
                        + (f" | held-out loss: {record['holdout_loss']:.4f}" if holdout is not None else ""))
            if save:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            if 'epoch' in callbacks:
                callbacks['epoch'](hipo.policy_model, hipo.tokenizer, record['loss'], list(record['component_losses'].values()))
            if early_stop and holdout is not None:
                if best is None or record["holdout_loss"] < best[0]:
                    last_epoch = epoch + 1 == stage.epochs  # nothing comes after it, so no copy is needed
                    best = (record["holdout_loss"], epoch + 1, None if last_epoch else hipo.snapshot())
                elif epoch + 1 - best[1] >= early_stop:
                    logger.info(f"Held-out loss has not improved since epoch {best[1]}: stopping {stage.name}")
                    break

        if best is not None:
            if best[1] != history[-1]["epoch"]:
                logger.info(f"Keeping epoch {best[1]} of {stage.name} (lowest held-out loss {best[0]:.4f})")
                hipo.restore(best[2])
            for record in history[stage_start:]:
                record["kept"] = record["epoch"] == best[1]
            best = None  # free the snapshot
            if save:
                (out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

        if save:
            path = out_dir / f"{index}-{stage.name}"
            logger.info(f"Saving {path}")
            # converted on the CPU: a bfloat16 copy on the GPU (13.6 GiB at 7B) stayed alive through the next stage
            state = {k: v.to("cpu", torch.bfloat16) if v.is_floating_point() else v.cpu()
                     for k, v in hipo.policy_model.state_dict().items()}
            hipo.policy_model.save_pretrained(path, state_dict=state)
            del state
            hipo.tokenizer.save_pretrained(path)
        if 'set' in callbacks:
            callbacks['set'](hipo.policy_model, hipo.tokenizer)

    return history
