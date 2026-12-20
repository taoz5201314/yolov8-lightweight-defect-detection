from ultralytics import YOLO
from ultralytics.nn.modules import C2f, SPPF
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import initialize_weights
from starnet_backbone import ConvBNReLU6, StarBlock


def set_layer_info(old, layer):
    layer.i = old.i
    layer.f = old.f
    layer.type = layer.__class__.__name__
    layer.np = sum(p.numel() for p in layer.parameters())
    return layer


def build_yolov8_starnet_model(nc=6):
    yolo = YOLO("yolov8n.yaml")
    model = DetectionModel(yolo.model.yaml, nc=nc, verbose=False)
    yolo.model = model
    layers = [
        ConvBNReLU6(3, 8, k=3, s=2),
        ConvBNReLU6(8, 16, k=3, s=2),
        StarBlock(16, mlp_ratio=4),
        ConvBNReLU6(16, 32, k=3, s=2),
        StarBlock(32, mlp_ratio=4),
        ConvBNReLU6(32, 64, k=3, s=2),
        StarBlock(64, mlp_ratio=4),
        ConvBNReLU6(64, 128, k=3, s=2),
        StarBlock(128, mlp_ratio=4),
        SPPF(128, 128, k=5),
    ]
    # 第 0 到 9 层仍然顺序连接，沿用原模型的跳接和需要缓存的层号。
    for i, layer in enumerate(layers):
        model.model[i] = set_layer_info(model.model[i], layer)

    # 主干变窄后，三处拼接的输入通道数变了。第 18 层仍是 64 + 128。
    model.model[12] = set_layer_info(model.model[12], C2f(128 + 64, 128))
    model.model[15] = set_layer_info(model.model[15], C2f(128 + 32, 64))
    model.model[21] = set_layer_info(model.model[21], C2f(128 + 128, 256))
    # 新加的 BatchNorm 也要用训练时的 eps 和 momentum。
    initialize_weights(model)
    return yolo, model


if __name__ == "__main__":
    from inspect_models import inspect_model

    _, model = build_yolov8_starnet_model()
    inspect_model(model)
