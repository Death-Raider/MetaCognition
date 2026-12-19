import re

import torch
from tqdm import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

# where answer_section stops reading: the end of the first block, and the end of the "Ra:" line
END_OF_BLOCK = re.compile(r'\n\s*(?:#+\s*)?(?:Example \d+\s*:|Question\s*:|Now follow the same)')
RA_LABEL = re.compile(r'\bRa\b[*\s]*:[*\s]*(.*)', flags=re.DOTALL)
END_OF_ANSWER = re.compile(r'\n|  +|\bRq\b[*\s]*:|\((?:Note|Wait)\b')


class AnswerIsFinal(StoppingCriteria):
    """Stop each sequence once more text can no longer change what answer_section reads from it."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_length:], skip_special_tokens=True)
        return torch.tensor([answer_is_final(text) for text in texts], dtype=torch.bool, device=input_ids.device)


def render_prompt(tokenizer, text, chat=False):
    """The prompt as the model sees it. chat: as the user turn of the model's chat template, ready for the
    assistant's reply (the template's own special tokens included, so tokenize it with add_special_tokens=False).
    Training and evaluation both use this, so they always agree."""
    if not chat:
        return text
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def generate_batch(model, tokenizer, prompts, max_new_tokens=1024, stop_at_answer=True, chat=False):
    """Greedy completions, without the prompts.

    stop_at_answer: end a completion as soon as its scored answer is complete (see answer_is_final).
    Models otherwise run to max_new_tokens, repeating the answer, so this saves most of the time.
    chat: the prompts were rendered with render_prompt(chat=True), so add no special tokens of our own.
    """
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, padding_side='left',
                       add_special_tokens=not chat).to(model.device)
    stopping = StoppingCriteriaList([AnswerIsFinal(tokenizer, inputs['input_ids'].shape[1])]) if stop_at_answer else None
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopping,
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
    text = END_OF_BLOCK.split(text)[0]
    answer = RA_LABEL.search(text)
    if answer:
        # the models also use two spaces as a line break
        text = END_OF_ANSWER.split(answer.group(1))[0]
    return text.strip()


def answer_is_final(text: str) -> bool:
    """True once nothing appended to `text` can change answer_section(text): the first block has ended,
    or its "Ra:" line has. Without either, the whole text may be the answer, so generation goes on."""
    text = text.lstrip()  # not strip(): a trailing line break is what ends the "Ra:" line
    if END_OF_BLOCK.search(text):
        return True
    answer = RA_LABEL.search(text)
    return bool(answer and END_OF_ANSWER.search(answer.group(1)))


def evaluate(model, tokenizer, dataset, score, prompt=None, limit=None, batch_size=20, max_new_tokens=1024, chat=False):
    """Run a benchmark. `score(pred_text, gold)` returns a dict that includes 'correct'."""
    prompt = prompt or dataset.default_prompt
    examples = list(dataset)[:limit or None]
    results = []
    with tqdm(total=len(examples), desc=dataset.name) as progress:
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            prompts = [render_prompt(tokenizer, prompt.format(query=ex["question"]), chat) for ex in batch]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens, chat=chat)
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
