"""Train one model through all stages in order: python -m Stage_5_HiPO_1Pass.sequential_runner"""
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, trained_elsewhere, training

STAGES = [
    Stage("Rq-bias",   rq=0.60, mt=0.15, ra=0.15, full=0.10, lr=1e-5),  # stronger query alignment
    Stage("Mt-bias",   rq=0.20, mt=0.50, ra=0.20, full=0.10, lr=8e-6),  # more reasoning
    Stage("Ra-bias",   rq=0.15, mt=0.20, ra=0.50, full=0.15, lr=5e-6),  # force correct final answers
    Stage("full-bias", rq=0.10, mt=0.20, ra=0.20, full=0.50, lr=1e-6),  # overall coherence
    Stage("balanced",  rq=0.35, mt=0.30, ra=0.15, full=0.25, lr=5e-6),  # note: weights sum to 1.05
]

if __name__ == "__main__" and not trained_elsewhere("sequential"):
    config, hipo, loader, holdout = init()
    training(STAGES, hipo, loader, holdout=holdout, method='sequential', early_stop=config.early_stop)
