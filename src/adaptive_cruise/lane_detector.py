"""Ultra-Fast Lane Detection (UFLD) 车道线检测封装模块。"""

import os
import numpy as np
import cv2
import scipy.special
import torch
import torchvision.transforms as transforms
from PIL import Image

from ufld.model.model import parsingNet
from ufld.configs import culane as cfg
from ufld.data.constant import culane_row_anchor
from ufld.utils.visualization import visualize


class LaneDetector:
    def __init__(self, weights_path=None, use_gpu=True):
        if weights_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            weights_path = os.path.join(base_dir, "models", "culane_18.pth")
        self.device = "cuda" if torch.cuda.is_available() and use_gpu else "cpu"
        print(f"[INFO] LaneDetector using device: {self.device}")

        self.griding_num = cfg.griding_num
        self.num_lanes = cfg.num_lanes
        self.row_anchor = culane_row_anchor
        self.cls_num_per_lane = len(self.row_anchor)
        cls_dim = (self.griding_num + 1, self.cls_num_per_lane, self.num_lanes)

        self.model = parsingNet(
            size=(288, 800),
            pretrained=False,
            backbone="18",
            cls_dim=cls_dim,
            use_aux=False,
        )

        checkpoint = torch.load(weights_path, map_location=self.device)
        raw_state = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        compatible_state_dict = {
            (k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()
        }
        self.model.load_state_dict(compatible_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.img_transform = transforms.Compose([
            transforms.Resize((288, 800)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        col_sample = np.linspace(0, 800 - 1, self.griding_num)
        self.col_sample_w = col_sample[1] - col_sample[0]
        print("[INFO] Lane detector initialized successfully.")

    def detect_lanes(self, image_bgr, draw_on=None):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)

        input_tensor = self.img_transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)

        out_j = output[0].cpu().numpy()
        out_j = out_j[:, ::-1, :]
        prob = scipy.special.softmax(out_j[:-1, :, :], axis=0)
        idx = (np.arange(self.griding_num) + 1).reshape(-1, 1, 1)
        loc = np.sum(prob * idx, axis=0)
        out_arg = np.argmax(out_j, axis=0)
        loc[out_arg == self.griding_num] = 0

        decoded_lanes = []
        for lane_idx in range(self.num_lanes):
            lane_points = []
            if np.sum(loc[:, lane_idx] != 0) > 2:
                for k in range(loc.shape[0]):
                    if loc[k, lane_idx] > 0:
                        x = int(loc[k, lane_idx] * self.col_sample_w) - 1
                        y = int(self.row_anchor[self.cls_num_per_lane - 1 - k]) - 1
                        lane_points.append((x, y))
                    else:
                        lane_points.append(None)
            decoded_lanes.append(lane_points)

        target_img = draw_on if draw_on is not None else image_bgr
        return visualize(target_img, decoded_lanes, num_lanes=self.num_lanes)
