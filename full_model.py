from ultralytics.utils.torch_utils import initialize_weights
from test_starnet_yolo import build_yolov8_starnet_model
from c2f_star import replace_neck
from lscd_head import replace_head


def build_full_model(nc=6):
    _, model = build_yolov8_starnet_model(nc=nc)
    replace_neck(model)
    replace_head(model, nc)
    initialize_weights(model)
    return model


if __name__ == "__main__":
    from inspect_models import inspect_model

    inspect_model(build_full_model())
