import re

import torch
from tqdm import tqdm


def generate_batch(model, tokenizer, prompts, max_new_tokens=1024):
    """Greedy completions, without the prompts."""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, padding_side='left').to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    # cut by tokens: decoding doesn't always reproduce the prompt character by character
    completions = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return [text.strip() for text in completions]


def answer_section(text: str) -> str:
    """The part of a completion that states the answer to the question that was asked.

    Few-shot prompted models often carry on after the answer: another "Rq: ... Mt: ..." block, an
    invented question, or notes to the user. So only the first block counts, and within it only
    the first line after "Ra:" (if there is one).
    """
    text = text.strip()
    text = re.split(r'\n\s*(?:#+\s*)?(?:Example \d+\s*:|Question\s*:|Now follow the same)', text)[0]
    answer = re.search(r'\bRa\b[*\s]*:[*\s]*(.*)', text, flags=re.DOTALL)
    if answer:
        # the models also use two spaces as a line break
        text = re.split(r'\n|  +|\bRq\b[*\s]*:|\((?:Note|Wait)\b', answer.group(1))[0]
    return text.strip()


def evaluate(model, tokenizer, dataset, score, prompt=None, limit=None, batch_size=20, max_new_tokens=1024):
    """Run a benchmark. `score(pred_text, gold)` returns a dict that includes 'correct'."""
    prompt = prompt or dataset.default_prompt
    examples = list(dataset)[:limit or None]
    results = []
    with tqdm(total=len(examples), desc=dataset.name) as progress:
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            texts = generate_batch(model, tokenizer, [prompt.format(query=ex["question"]) for ex in batch], max_new_tokens)
            for ex, text in zip(batch, texts):
                results.append({
                    "bench": dataset.name,
                    "question": ex["question"],
                    "gold": ex["answer"],
                    "pred_text": text,
                    **score(text, ex["answer"]),
                })
            progress.update(len(batch))
            progress.set_postfix(acc=f"{sum(r['correct'] for r in results) / len(results):.2%}")
    return results
