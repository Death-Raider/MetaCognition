"""Runs on CPU with a tiny random Qwen2; only the Qwen2.5 tokenizer is downloaded."""
import sys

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
        # the response carries the labels the prompt asks for, outside the segment spans
        response = hipo.tokenizer.decode([t for t, m in zip(seq["input_ids"], seq["response_mask"]) if m])
        assert response.startswith("\nRq: ") and "\nMt: " in response and "\nRa: " in response
        for i, name in enumerate(COMPONENTS):
            ids = [t for t, c in zip(seq["input_ids"], seq["component"]) if c == i + 1]
            assert hipo.tokenizer.decode(ids).strip() == row[f"{name}_a"].strip()


def test_log_probs_match_an_unpadded_forward_pass(hipo, rows):
    batch = hipo.collate_fn([hipo.encode_pair(row) for row in rows[:3]])
    got = hipo.compute_log_probs(hipo.ref_model, batch["chosen"], grad=False)
    for b, row in enumerate(rows[:3]):
        seq = hipo.encode(row["query"], [row[f"{c}_a"] for c in COMPONENTS])
        ids = torch.tensor([seq["input_ids"]])
        with torch.no_grad():  # on CPU, compute_log_probs runs in float32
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
        hipo.zero_grad()
        loss, _ = hipo.hipo_loss(batch, [0.25] * 4)
        loss.backward()
        hipo.optimizer_step()
    assert hipo.hipo_loss(batch, [0.25] * 4)[0] < first


@pytest.mark.parametrize("method", ["sequential", "individual", "sft"])
def test_training_uses_each_stage_lr_and_saves(hipo, short, tmp_path, monkeypatch, method):
    monkeypatch.setattr(HiPO_trainer, "PATH_CHECKPOINTS", tmp_path)
    loader = DataLoader(short, batch_size=2, collate_fn=hipo.collate_fn)
    stages = [Stage("first", rq=1.0, lr=1e-3, epochs=2), Stage("second", full=1.0, lr=2e-4, epochs=1)]
    seen = []
    callbacks = {"batch": lambda *_: seen.append(hipo.lr)}

    history = training(stages, hipo, loader, method=method, callbacks=callbacks)

    assert seen == [1e-3] * 4 + [2e-4] * 2
    assert len(history) == 3
    saved = AutoModelForCausalLM.from_pretrained(tmp_path / method / "1-second", dtype=torch.bfloat16)
    for a, b in zip(saved.parameters(), hipo.policy_model.parameters()):
        assert torch.equal(a, b.to(torch.bfloat16))


def test_holdout_loss_is_recorded_and_does_not_train(hipo, short, tmp_path, monkeypatch):
    monkeypatch.setattr(HiPO_trainer, "PATH_CHECKPOINTS", tmp_path)
    loader = DataLoader(short[:2], batch_size=2, collate_fn=hipo.collate_fn)
    holdout = DataLoader(short[2:], batch_size=2, collate_fn=hipo.collate_fn)
    before = {}

    def snapshot(model, *_):
        before.update({k: v.clone() for k, v in model.state_dict().items()})

    history = training([Stage("only", full=1.0, lr=1e-3, epochs=1)], hipo, loader, method="individual",
                       save=False, holdout=holdout, callbacks={"batch": snapshot})
    record = history[0]
    assert record["holdout_loss"] > 0 and set(record["holdout_component_losses"]) == {*COMPONENTS, "full"}
    # held-out evaluation after the last batch leaves the weights and the training mode as they were
    assert all(torch.equal(before[k], v) for k, v in hipo.policy_model.state_dict().items())
    assert hipo.policy_model.training


def train_steps(hipo, batches, steps=3):
    for _ in range(steps):
        for batch in batches:
            hipo.zero_grad()
            loss, _ = hipo.hipo_loss(batch, [0.25] * 4)
            loss.backward()
            hipo.optimizer_step()
    return {k: v.clone() for k, v in hipo.policy_model.state_dict().items()}


def test_memory_savers_give_the_same_training(tiny_model, short):
    """Cached reference log-probs and the in-backward optimizer step change memory use, not the maths."""
    template = "Question: {query}"
    results = {}
    for cache, in_backward in ((False, False), (True, False), (False, True), (True, True)):
        hipo = HierarchicalPreferenceOptimization(BETA=0.2, PROMPT_TEMPLATE=template, DEVICE="cpu",
                                                  STEP_IN_BACKWARD=in_backward)
        hipo.load_reference(tiny_model)
        torch.manual_seed(0)
        hipo.reset_policy(lr=1e-3)
        pairs = [{side: dict(seq) for side, seq in pair.items()} for pair in short]
        if cache:
            hipo.cache_reference(pairs, batch_size=2)
            assert hipo.ref_model is None
        batches = [hipo.collate_fn(pairs[i:i + 2]) for i in range(0, len(pairs), 2)]
        results[(cache, in_backward)] = train_steps(hipo, batches)
        if in_backward:
            assert all(p.grad is None for p in hipo.policy_model.parameters())  # freed as it went
    base = results[(False, False)]
    start = AutoModelForCausalLM.from_pretrained(tiny_model).state_dict()
    assert any(not torch.allclose(base[k], start[k].float()) for k in start), "training should move the weights"
    for key, state in results.items():
        for name, value in state.items():
            assert torch.allclose(value, base[name], rtol=1e-5, atol=1e-7), (key, name)


def test_skipped_stages_are_not_trained_and_keep_their_history(hipo, short, tmp_path, monkeypatch):
    monkeypatch.setattr(HiPO_trainer, "PATH_CHECKPOINTS", tmp_path)
    loader = DataLoader(short, batch_size=2, collate_fn=hipo.collate_fn)
    stages = [Stage("a", full=1.0, lr=1e-3, epochs=1), Stage("b", rq=1.0, lr=2e-4, epochs=1)]
    first = training(stages, hipo, loader, method="individual")
    monkeypatch.setenv("HIPO_SKIP_STAGES", "0-a")
    seen = []
    second = training(stages, hipo, loader, method="individual", callbacks={"batch": lambda *_: seen.append(hipo.lr)})
    assert seen == [2e-4] * 2  # only stage b trained
    assert [r["name"] for r in second] == ["a", "b"] and second[0] == first[0]


def test_init_splits_shuffled_rows_without_overlap(tiny_model, tmp_path, monkeypatch):
    config = HiPO_trainer.PATH_CONFIG.read_text(encoding="utf-8")
    for key, value in {"MODEL_NAME": tiny_model, "DATA_LIMIT": "12", "HOLDOUT": "6", "MAX_LEN": "4096"}.items():
        config = "\n".join(f"{key} = {value}" if line.startswith(f"{key} =") else line for line in config.splitlines())
    (tmp_path / "config.cfg").write_text(config, encoding="utf-8")
    monkeypatch.setattr(HiPO_trainer, "PATH_CONFIG", tmp_path / "config.cfg")
    monkeypatch.setattr(sys.modules["ConfigSchema"], "ALLOWED_MODELS", [tiny_model])
    _, hipo, loader, holdout = HiPO_trainer.init()

    def prompt(seq):  # template + query: everything before the response
        return hipo.tokenizer.decode([t for t, m in zip(seq["input_ids"], seq["response_mask"]) if not m])

    def queries(pairs):
        return {prompt(pair["chosen"]) for pair in pairs}
    train, held = queries(loader.dataset), queries(holdout.dataset)
    assert len(train) == 12 and len(held) == 6 and not train & held
    first_rows = queries(hipo.encode_pair(row) for row in load_dataset_rows(limit=12))
    assert train != first_rows  # shuffled with SEED, not the file's first rows
    assert all("ref" in pair["chosen"] for pair in loader.dataset + holdout.dataset)  # CACHE_REFERENCE = 1


# ---------- OLMo-3 in its chat template (CHAT_TEMPLATE = 1) ----------

OLMO = "allenai/Olmo-3-7B-Instruct-SFT"


@pytest.fixture(scope="module")
def tiny_olmo(tmp_path_factory):
    """A tiny random Olmo3 with the real tokenizer; a sliding window shorter than the sequences, so both
    attention types are exercised as in the 7B model."""
    from transformers import Olmo3Config, Olmo3ForCausalLM
    path = str(tmp_path_factory.mktemp("olmo"))
    tokenizer = AutoTokenizer.from_pretrained(OLMO)
    torch.manual_seed(0)
    config = Olmo3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=4, sliding_window=64,
                         layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    Olmo3ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture
def olmo_hipo(tiny_olmo):
    template = PATH_PROMPT_INSTRUCTION.read_text(encoding="utf-8").strip()
    hipo = HierarchicalPreferenceOptimization(BETA=0.2, PROMPT_TEMPLATE=template, DEVICE="cpu", CHAT_TEMPLATE=True)
    hipo.load_reference(tiny_olmo)
    hipo.reset_policy(lr=1e-3)
    return hipo


def test_chat_encoding_is_exactly_the_models_own_chat_format(olmo_hipo, rows):
    tok = olmo_hipo.tokenizer
    for row in rows:
        segments = [row[f"{c}_a"] for c in COMPONENTS]
        seq = olmo_hipo.encode(row["query"], segments)
        response = "\n".join(f"{c}: {s}" for c, s in zip(COMPONENTS, segments))
        messages = [{"role": "user", "content": olmo_hipo.prompt_template.format(query=row["query"])},
                    {"role": "assistant", "content": response}]
        expected = tok.apply_chat_template(messages, tokenize=True)
        expected = expected["input_ids"] if isinstance(expected, dict) else expected
        assert seq["input_ids"] == list(expected)  # same tokens AllenAI fine-tuned on, ending in EOS
        # the loss covers exactly the assistant's reply
        reply = tok.decode([t for t, m in zip(seq["input_ids"], seq["response_mask"]) if m])
        assert reply == response + tok.eos_token
        for i, name in enumerate(COMPONENTS):
            ids = [t for t, c in zip(seq["input_ids"], seq["component"]) if c == i + 1]
            assert tok.decode(ids).strip() == row[f"{name}_a"].strip()


def test_evaluation_prompt_matches_training_prompt(olmo_hipo, rows):
    from Benchmarking.common import render_prompt
    tok = olmo_hipo.tokenizer
    seq = olmo_hipo.encode(rows[0]["query"], [rows[0][f"{c}_a"] for c in COMPONENTS])
    prompt = render_prompt(tok, olmo_hipo.prompt_template.format(query=rows[0]["query"]), chat=True)
    eval_ids = tok([prompt], padding=True, padding_side="left", add_special_tokens=False)["input_ids"][0]
    assert eval_ids == [t for t, m in zip(seq["input_ids"], seq["response_mask"]) if not m]


def test_olmo_log_probs_match_an_unpadded_forward_pass_and_training_works(olmo_hipo, rows):
    pairs = [olmo_hipo.encode_pair(row) for row in rows[:3]]
    assert len({len(p["chosen"]["input_ids"]) for p in pairs}) > 1  # padding is exercised
    batch = olmo_hipo.collate_fn(pairs)
    got = olmo_hipo.compute_log_probs(olmo_hipo.ref_model, batch["chosen"], grad=False)
    for b, pair in enumerate(pairs):
        seq = pair["chosen"]
        ids = torch.tensor([seq["input_ids"]])
        with torch.no_grad():
            log_probs = olmo_hipo.ref_model(ids).logits[0].float().log_softmax(-1)
        expected = [0.0] * 4
        for t in range(1, ids.shape[1]):
            value = log_probs[t - 1, ids[0, t]].item()
            if seq["response_mask"][t]:
                expected[3] += value
            if seq["component"][t]:
                expected[seq["component"][t] - 1] += value
        assert got[:, b].tolist() == pytest.approx(expected, rel=2e-3)

    olmo_hipo.policy_model.load_state_dict({k: v.float() for k, v in olmo_hipo.ref_model.state_dict().items()})
    first, _ = olmo_hipo.hipo_loss(batch, [0.25] * 4)
    for _ in range(3):
        olmo_hipo.zero_grad()
        loss, _ = olmo_hipo.hipo_loss(batch, [0.25] * 4)
        loss.backward()
        olmo_hipo.optimizer_step()
    assert olmo_hipo.hipo_loss(batch, [0.25] * 4)[0] < first


@pytest.mark.parametrize("in_backward", [False, True])
def test_early_stop_keeps_the_best_held_out_epoch(tiny_model, short, monkeypatch, in_backward):
    """Held-out losses 0.5, 0.4, 0.6: stop after epoch 3 and continue from epoch 2, weights and optimizer state."""
    hipo = HierarchicalPreferenceOptimization(BETA=0.2, PROMPT_TEMPLATE="Question: {query}", DEVICE="cpu",
                                              STEP_IN_BACKWARD=in_backward)
    hipo.load_reference(tiny_model)
    loader = DataLoader(short, batch_size=2, collate_fn=hipo.collate_fn)
    scripted = iter([0.5, 0.4, 0.6, 0.3, 0.2])  # stage 1: 3 epochs; stage 2: 2 epochs, both improving
    monkeypatch.setattr(HiPO_trainer, "holdout_loss", lambda *a, **k: (next(scripted), [0.0] * 4))

    after_epoch, at_stage_end = [], []

    def state():
        model = {k: v.clone() for k, v in hipo.policy_model.state_dict().items()}
        optim = [{k: v.clone() for k, v in s.items() if torch.is_tensor(v)}
                 for o in hipo._optimizers for s in o.state.values()]
        return model, optim

    stages = [Stage("one", full=1.0, lr=1e-3, epochs=5), Stage("two", full=1.0, lr=1e-3, epochs=2)]
    history = training(stages, hipo, loader, method="sequential", save=False, holdout=object(), early_stop=1,
                       callbacks={"epoch": lambda *_: after_epoch.append(state()),
                                  "set": lambda *_: at_stage_end.append(state())})

    assert [(r["name"], r["epoch"], r["kept"]) for r in history] == [
        ("one", 1, False), ("one", 2, True), ("one", 3, False), ("two", 1, False), ("two", 2, True)]
    (best_model, best_optim), (stage_end_model, stage_end_optim) = after_epoch[1], at_stage_end[0]
    assert all(torch.equal(best_model[k], v) for k, v in stage_end_model.items())
    assert len(best_optim) == len(stage_end_optim) > 0
    assert all(torch.equal(a[k], b[k]) for a, b in zip(best_optim, stage_end_optim) for k in a)
    assert any(not torch.equal(after_epoch[2][0][k], best_model[k]) for k in best_model)  # epoch 3 did differ
    # the best epoch was the last one: nothing restored, the weights are the final ones
    assert all(torch.equal(after_epoch[4][0][k], v) for k, v in at_stage_end[1][0].items())
