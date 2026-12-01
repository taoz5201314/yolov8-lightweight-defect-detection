from ultralytics.utils.torch_utils import initialize_weights
from train_common import run, DetectionTrainer
from test_starnet_yolo import build_yolov8_starnet_model

class StarNetTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model = build_yolov8_starnet_model(nc=self.data["nc"])[1]
        initialize_weights(model)
        return model

if __name__ == '__main__':
    run(StarNetTrainer,'ablation_starnet_100')
