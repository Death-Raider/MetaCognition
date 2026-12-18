import json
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
    """Load config, tokenizer, reference model and data. Returns (config, hipo, loader)."""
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
    )
    hipo.load_reference(config.model_name)

    rows = load_dataset_rows(limit=config.data_limit)
    pairs = [pair for pair in (hipo.encode_pair(row) for row in tqdm(rows, desc="Tokenizing")) if pair]
    logger.info(f"{len(pairs)} training pairs ({len(rows) - len(pairs)} dropped: longer than {config.max_len} tokens)")

    loader = DataLoader(pairs, batch_size=config.batch_size, shuffle=True, collate_fn=hipo.collate_fn,
                        generator=torch.Generator().manual_seed(config.seed))
    return config, hipo, loader


def training(stages: list[Stage], hipo: HierarchicalPreferenceOptimization, loader: DataLoader,
             method: str = 'sequential', save: bool = True, callbacks: dict | None = None):
    """Train through the stages and return one history record per epoch.

    sequential: each stage continues from the previous one.
    individual / sft: each stage starts again from the base model.
    callbacks: 'batch'(model, tokenizer, loss, components), 'epoch'(same), 'set'(model, tokenizer).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    callbacks = callbacks or {}
    out_dir = PATH_CHECKPOINTS / method
    history = []

    for index, stage in enumerate(stages):
        logger.info(f"Stage {index + 1}/{len(stages)} ({method}): {stage}")
        if index == 0 or method != 'sequential':
            hipo.reset_policy(stage.lr)
        hipo.set_lr(stage.lr)

        for epoch in range(stage.epochs):
            total_loss, total_components = 0.0, torch.zeros(4, device=hipo.device)
            progress = tqdm(loader, desc=f"{stage.name} epoch {epoch + 1}/{stage.epochs}")
            for batch in progress:
                hipo.policy_optimizer.zero_grad(set_to_none=True)
                if method == 'sft':
                    loss, components = hipo.sft_loss(batch), torch.zeros(4, device=hipo.device)
                else:
                    loss, components = hipo.hipo_loss(batch, stage.weights)
                loss.backward()
                hipo.policy_optimizer.step()

                total_loss += loss.item()
                total_components += components
                progress.set_postfix(loss=f"{loss.item():.4f}")
                if 'batch' in callbacks:
                    callbacks['batch'](hipo.policy_model, hipo.tokenizer, loss.item(), components.tolist())

            record = {
                "stage": index, **asdict(stage), "epoch": epoch + 1, "loss": total_loss / len(loader),
                "component_losses": dict(zip((*COMPONENTS, "full"), (total_components / len(loader)).tolist())),
            }
            history.append(record)
            logger.info(f"Epoch {epoch + 1} loss: {record['loss']:.4f} components: {record['component_losses']}")
            if save:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            if 'epoch' in callbacks:
                callbacks['epoch'](hipo.policy_model, hipo.tokenizer, record['loss'], list(record['component_losses'].values()))

        if save:
            path = out_dir / f"{index}-{stage.name}"
            logger.info(f"Saving {path}")
            state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in hipo.policy_model.state_dict().items()}
            hipo.policy_model.save_pretrained(path, state_dict=state)
            hipo.tokenizer.save_pretrained(path)
        if 'set' in callbacks:
            callbacks['set'](hipo.policy_model, hipo.tokenizer)

    return history
