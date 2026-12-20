from train_common import run, DetectionTrainer
from full_model import build_full_model


class FullModelTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_full_model(nc=self.data["nc"])


if __name__ == "__main__":
    run(FullModelTrainer, "full_model_100")
