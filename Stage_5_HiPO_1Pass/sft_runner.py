"""SFT baseline on the chosen responses: python -m Stage_5_HiPO_1Pass.sft_runner"""
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, training

STAGES = [Stage("SFT", lr=1e-5)]

if __name__ == "__main__":
    config, hipo, loader, holdout = init()
    training(STAGES, hipo, loader, holdout=holdout, method='sft', early_stop=config.early_stop)
