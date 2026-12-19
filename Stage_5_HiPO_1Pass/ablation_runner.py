"""Train DPO and each single segment separately from the base model: python -m Stage_5_HiPO_1Pass.ablation_runner"""
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, trained_elsewhere, training

STAGES = [
    Stage("DPO",       full=1.0, lr=1e-6),
    Stage("Rq-only",   rq=1.0,   lr=1e-6),
    Stage("Mt-only",   mt=1.0,   lr=1e-6),
    Stage("Ra-only",   ra=1.0,   lr=1e-6),
]

if __name__ == "__main__" and not trained_elsewhere("individual"):
    config, hipo, loader, holdout = init()
    training(STAGES, hipo, loader, holdout=holdout, method='individual', early_stop=config.early_stop)
