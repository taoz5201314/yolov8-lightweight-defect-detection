from train_common import run, DetectionTrainer
from lscd_head import build_yolov8_lscd_model


class LSCDTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_yolov8_lscd_model(nc=self.data["nc"])


if __name__ == "__main__":
    run(LSCDTrainer, "ablation_lscd_100")
