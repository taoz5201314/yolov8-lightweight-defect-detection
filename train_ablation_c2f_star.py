from ultralytics.utils.torch_utils import initialize_weights
from train_common import run, DetectionTrainer
from c2f_star import build_yolov8_c2f_star_model

class C2fStarTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model = build_yolov8_c2f_star_model(nc=self.data["nc"])
        initialize_weights(model)
        return model

if __name__ == '__main__':
    run(C2fStarTrainer,'ablation_c2f_star_100')
