"""Train every weight setting separately from the base model: python -m Stage_5_HiPO_1Pass.ablation_runner"""
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, training

STAGES = [
    Stage("DPO",       full=1.0, lr=1e-6),
    Stage("Rq-only",   rq=1.0,   lr=1e-6),
    Stage("Mt-only",   mt=1.0,   lr=1e-6),
    Stage("Ra-only",   ra=1.0,   lr=1e-6),
    Stage("Rq-bias",   rq=0.60, mt=0.15, ra=0.15, full=0.10, lr=1e-6),  # stronger query alignment
    Stage("Mt-bias",   rq=0.20, mt=0.50, ra=0.20, full=0.10, lr=8e-6),  # more reasoning
    Stage("Ra-bias",   rq=0.15, mt=0.20, ra=0.50, full=0.15, lr=5e-6),  # force correct final answers
    Stage("full-bias", rq=0.10, mt=0.20, ra=0.20, full=0.50, lr=1e-6),  # overall coherence
]

if __name__ == "__main__":
    _, hipo, loader, holdout = init()
    training(STAGES, hipo, loader, holdout=holdout, method='individual')
