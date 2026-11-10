# internal
from src.game.train import GameTrainer


if __name__ == "__main__":
    trainer = GameTrainer("test_train_policy", "policy")
    
    trainer.train_multiple(1)
