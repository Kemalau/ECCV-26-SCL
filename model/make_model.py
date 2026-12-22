import torch
import torch.nn as nn

from .vit import vit_base_patch16_224_TransReID


def weights_init_kaiming(module):
    classname = module.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(module.weight, a=0, mode="fan_out")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if module.affine:
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0.0)


def weights_init_classifier(module):
    classname = module.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(module.weight, std=0.001)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


def build_norm(num_features, dist_train):
    if dist_train:
        return nn.SyncBatchNorm(num_features)
    return nn.BatchNorm1d(num_features)


class SCLModel(nn.Module):
    def __init__(self, num_classes, species_num, cfg):
        super().__init__()
        if cfg.MODEL.TRANSFORMER_TYPE != "vit_base_patch16_224_TransReID":
            raise ValueError(
                "This clean SCL release only supports "
                "vit_base_patch16_224_TransReID."
            )

        self.image_encoder = vit_base_patch16_224_TransReID(cfg)
        self.in_planes = getattr(self.image_encoder, "embed_dim", 768)
        self.num_classes = num_classes
        self.neck_feat = cfg.TEST.NECK_FEAT

        self.cls_norm = nn.LayerNorm(self.in_planes)
        self.bottleneck = build_norm(self.in_planes, cfg.MODEL.DIST_TRAIN)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        if cfg.MODEL.PRETRAIN_CHOICE == "imagenet":
            self.image_encoder.load_param(cfg.MODEL.PRETRAIN_PATH)
            print(f"Loaded ImageNet pretrained weights from {cfg.MODEL.PRETRAIN_PATH}")

    def forward(self, forward_type="main", x=None, label=None, spe_label=None, **kwargs):
        if forward_type != "main":
            raise ValueError("The clean SCL model only supports forward_type='main'.")
        if x is None:
            raise ValueError("Input tensor x is required.")

        features = self.image_encoder(forward_type="main", x=x)
        global_feat = self.cls_norm(features[:, 0])
        extra_info = {"semantic_feat": global_feat}

        feat = self.bottleneck(global_feat)
        if self.training:
            cls_score = self.classifier(feat)
            return cls_score, global_feat, extra_info

        if self.neck_feat == "after":
            return feat, feat
        return global_feat, feat

    def load_param(self, trained_path, strict=False):
        param_dict = torch.load(trained_path, map_location="cpu")
        if "model" in param_dict:
            param_dict = param_dict["model"]
        if "state_dict" in param_dict:
            param_dict = param_dict["state_dict"]

        state = {k.removeprefix("module."): v for k, v in param_dict.items()}
        if strict:
            self.load_state_dict(state, strict=True)
            return

        model_state = self.state_dict()
        compatible = {}
        for key, value in state.items():
            for old in ("scnorm_before_bn.base.", "fdsnorm_before_bn.base."):
                if key.startswith(old):
                    key = "cls_norm." + key[len(old):]
            if key in model_state and model_state[key].shape == value.shape:
                compatible[key] = value
        self.load_state_dict(compatible, strict=False)
        print(f"Loaded {len(compatible)} tensors from {trained_path}")


def make_model(cfg, num_class, species_num):
    print("=========== building SCL model ===========")
    return SCLModel(num_class, species_num, cfg)
