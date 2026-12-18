"""SFT baseline on the chosen responses: python -m Stage_5_HiPO_1Pass.sft_runner"""
from Stage_5_HiPO_1Pass.HiPO_trainer import Stage, init, training

STAGES = [Stage("SFT", lr=1e-5)]

if __name__ == "__main__":
    _, hipo, loader = init()
    training(STAGES, hipo, loader, method='sft')
