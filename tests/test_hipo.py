"""Runs on CPU with a tiny random Qwen2; only the Qwen2.5 tokenizer is downloaded."""
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from Stage_5_HiPO_1Pass import HiPO_trainer
from Stage_5_HiPO_1Pass.HiPO import COMPONENTS, HierarchicalPreferenceOptimization
from Stage_5_HiPO_1Pass.HiPO_trainer import PATH_PROMPT_INSTRUCTION, Stage, load_dataset_rows, training


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny"))
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=tokenizer.eos_token_id)
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture
def hipo(tiny_model):
    template = PATH_PROMPT_INSTRUCTION.read_text(encoding="utf-8").strip()
    hipo = HierarchicalPreferenceOptimization(BETA=0.2, PROMPT_TEMPLATE=template, DEVICE="cpu")
    hipo.load_reference(tiny_model)
    hipo.reset_policy(lr=1e-3)
    return hipo


@pytest.fixture(scope="module")
def rows():
    return load_dataset_rows(limit=8)


@pytest.fixture
def short(hipo, rows):
    """Few tokens per row: bfloat16 training steps are slow on a CPU."""
    hipo.prompt_template = "Question: {query}"
    return [hipo.encode_pair({k: v[:40] for k, v in row.items()}) for row in rows[:4]]


def test_components_cover_the_right_text(hipo, rows):
    for row in rows:
        seq = hipo.encode(row["query"], [row[f"{c}_a"] for c in COMPONENTS])
        assert seq["input_ids"][-1] == hipo.tokenizer.eos_token_id
        assert "{query}" not in hipo.tokenizer.decode(seq["input_ids"])
        for i, name in enumerate(COMPONENTS):
            ids = [t for t, c in zip(seq["input_ids"], seq["component"]) if c == i + 1]
            assert hipo.tokenizer.decode(ids).strip() == row[f"{name}_a"].strip()


def test_log_probs_match_an_unpadded_forward_pass(hipo, rows):
    batch = hipo.collate_fn([hipo.encode_pair(row) for row in rows[:3]])
    got = hipo.compute_log_probs(hipo.ref_model, batch["chosen"], grad=False)
    for b, row in enumerate(rows[:3]):
        seq = hipo.encode(row["query"], [row[f"{c}_a"] for c in COMPONENTS])
        ids = torch.tensor([seq["input_ids"]])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            log_probs = hipo.ref_model(ids).logits[0].float().log_softmax(-1)
        expected = [0.0] * 4
        for t in range(1, ids.shape[1]):
            value = log_probs[t - 1, ids[0, t]].item()
            if seq["response_mask"][t]:
                expected[3] += value
            if seq["component"][t]:
                expected[seq["component"][t] - 1] += value
        assert got[:, b].tolist() == pytest.approx(expected, rel=2e-3)


def test_loss_starts_at_log2_and_training_lowers_it(hipo, short):
    batch = hipo.collate_fn(short)
    hipo.policy_model.load_state_dict({k: v.float() for k, v in hipo.ref_model.state_dict().items()})
    first, components = hipo.hipo_loss(batch, [0.25] * 4)
    assert components.tolist() == pytest.approx([0.6931] * 4, abs=0.05)
    for _ in range(5):
        hipo.policy_optimizer.zero_grad()
        loss, _ = hipo.hipo_loss(batch, [0.25] * 4)
        loss.backward()
        hipo.policy_optimizer.step()
    assert hipo.hipo_loss(batch, [0.25] * 4)[0] < first


@pytest.mark.parametrize("method", ["sequential", "individual", "sft"])
def test_training_uses_each_stage_lr_and_saves(hipo, short, tmp_path, monkeypatch, method):
    monkeypatch.setattr(HiPO_trainer, "PATH_CHECKPOINTS", tmp_path)
    loader = DataLoader(short, batch_size=2, collate_fn=hipo.collate_fn)
    stages = [Stage("first", rq=1.0, lr=1e-3, epochs=2), Stage("second", full=1.0, lr=2e-4, epochs=1)]
    seen = []
    callbacks = {"batch": lambda *_: seen.append(hipo.policy_optimizer.param_groups[0]["lr"])}

    history = training(stages, hipo, loader, method=method, callbacks=callbacks)

    assert seen == [1e-3] * 4 + [2e-4] * 2
    assert len(history) == 3
    saved = AutoModelForCausalLM.from_pretrained(tmp_path / method / "1-second", dtype=torch.bfloat16)
    for a, b in zip(saved.parameters(), hipo.policy_model.parameters()):
        assert torch.equal(a, b.to(torch.bfloat16))
