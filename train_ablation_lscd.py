from ultralytics.utils.torch_utils import initialize_weights
from train_common import run, DetectionTrainer
from lscd_head import build_yolov8_lscd_model

class LSCDTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model = build_yolov8_lscd_model(nc=self.data["nc"])
        initialize_weights(model)
        return model

if __name__ == '__main__':
    run(LSCDTrainer,'ablation_lscd_100')
