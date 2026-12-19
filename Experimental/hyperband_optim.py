"""Search stage weights, learning rate and epochs: python -m Experimental.hyperband_optim

Trials are scored on GSM8K *train* questions, so the test sets stay unseen until the final evaluation.
"""
from ray import tune
from ray.tune.schedulers import HyperBandScheduler

from Benchmarking.benchmark import bench
from Benchmarking.GSM8K_bench import GSM8K
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, training

MAX_EPOCHS = 5
VALIDATION_QUESTIONS = 100


def train_with_config(config):
    _, hipo, loader, _ = init()
    weights = {key: config[key] for key in ("rq", "mt", "ra", "full")}
    total = sum(weights.values())
    stage = Stage("trial", lr=config["lr"], epochs=MAX_EPOCHS, **{key: w / total for key, w in weights.items()})
    validation = GSM8K("train")

    def report(model, tokenizer, loss, components):
        results = bench(model, tokenizer, prompt_instruction=hipo.prompt_template, datasets=[validation],
                        limit=VALIDATION_QUESTIONS, use_judge=False, chat=hipo.chat_template)
        tune.report({"accuracy": results["correct"].mean(), "loss": loss})

    training([stage], hipo, loader, method="individual", save=False, callbacks={"epoch": report})


if __name__ == "__main__":
    search_space = {
        "rq": tune.uniform(0.0, 1.0),
        "mt": tune.uniform(0.0, 1.0),
        "ra": tune.uniform(0.0, 1.0),
        "full": tune.uniform(0.0, 1.0),
        "lr": tune.loguniform(1e-6, 1e-5),
    }
    tuner = tune.Tuner(
        tune.with_resources(train_with_config, resources={"cpu": 1, "gpu": 1}),
        tune_config=tune.TuneConfig(
            metric="accuracy", mode="max", num_samples=20,
            scheduler=HyperBandScheduler(max_t=MAX_EPOCHS, reduction_factor=3),  # stops weak trials early
        ),
        param_space=search_space,
    )
    best = tuner.fit().get_best_result()
    print("Best config:", best.config)
    print("Best metrics:", best.metrics)
