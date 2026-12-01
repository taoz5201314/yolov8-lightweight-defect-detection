from ultralytics.utils.torch_utils import initialize_weights
from train_common import run, DetectionTrainer
from full_model import build_full_model

class FullModelTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model = build_full_model(nc=self.data["nc"])
        initialize_weights(model)
        return model

if __name__ == '__main__':
    run(FullModelTrainer,'full_model_100')
