import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .models.backbone import Backbone, Joiner
from .models.position_encoding import PositionEmbeddingSine
from .models.reltr import RelTR
from .models.transformer import Transformer

CLASSES = ['N/A', 'airplane', 'animal', 'arm', 'bag', 'banana', 'basket', 'beach', 'bear', 'bed', 'bench', 'bike',
           'bird', 'board', 'boat', 'book', 'boot', 'bottle', 'bowl', 'box', 'boy', 'branch', 'building',
           'bus', 'cabinet', 'cap', 'car', 'cat', 'chair', 'child', 'clock', 'coat', 'counter', 'cow', 'cup',
           'curtain', 'desk', 'dog', 'door', 'drawer', 'ear', 'elephant', 'engine', 'eye', 'face', 'fence',
           'finger', 'flag', 'flower', 'food', 'fork', 'fruit', 'giraffe', 'girl', 'glass', 'glove', 'guy',
           'hair', 'hand', 'handle', 'hat', 'head', 'helmet', 'hill', 'horse', 'house', 'jacket', 'jean',
           'kid', 'kite', 'lady', 'lamp', 'laptop', 'leaf', 'leg', 'letter', 'light', 'logo', 'man', 'men',
           'motorcycle', 'mountain', 'mouth', 'neck', 'nose', 'number', 'orange', 'pant', 'paper', 'paw',
           'people', 'person', 'phone', 'pillow', 'pizza', 'plane', 'plant', 'plate', 'player', 'pole', 'post',
           'pot', 'racket', 'railing', 'rock', 'roof', 'room', 'screen', 'seat', 'sheep', 'shelf', 'shirt',
           'shoe', 'short', 'sidewalk', 'sign', 'sink', 'skateboard', 'ski', 'skier', 'sneaker', 'snow',
           'sock', 'stand', 'street', 'surfboard', 'table', 'tail', 'tie', 'tile', 'tire', 'toilet', 'towel',
           'tower', 'track', 'train', 'tree', 'truck', 'trunk', 'umbrella', 'vase', 'vegetable', 'vehicle',
           'wave', 'wheel', 'window', 'windshield', 'wing', 'wire', 'woman', 'zebra']

REL_CLASSES = ['__background__', 'above', 'across', 'against', 'along', 'and', 'at', 'attached to', 'behind',
               'belonging to', 'between', 'carrying', 'covered in', 'covering', 'eating', 'flying in', 'for',
               'from', 'growing on', 'hanging from', 'has', 'holding', 'in', 'in front of', 'laying on',
               'looking at', 'lying on', 'made of', 'mounted on', 'near', 'of', 'on', 'on back of', 'over',
               'painted on', 'parked on', 'part of', 'playing', 'riding', 'says', 'sitting on', 'standing on',
               'to', 'under', 'using', 'walking in', 'walking on', 'watching', 'wearing', 'wears', 'with']


class RelTr:
    def __init__(self, ckpt_path, obj_thresh, sbj_thresh, rel_thresh, top_k):
        self.top_k = top_k
        self.obj_thresh = obj_thresh
        self.sbj_thresh = sbj_thresh
        self.rel_thresh = rel_thresh
        position_embedding = PositionEmbeddingSine(128, normalize=True)
        backbone = Backbone('resnet50', False, False, False)
        backbone = Joiner(backbone, position_embedding)
        backbone.num_channels = 2048
        transformer = Transformer(d_model=256, dropout=0.1, nhead=8,
                                  dim_feedforward=2048,
                                  num_encoder_layers=6,
                                  num_decoder_layers=6,
                                  normalize_before=False,
                                  return_intermediate_dec=True)

        self.model = RelTR(backbone, transformer, num_classes=151, num_rel_classes=51,
                           num_entities=100, num_triplets=200)

        # The checkpoint is pretrained on Visual Genome
        # ckpt = torch.hub.load_state_dict_from_url(
        #     url='https://cloud.tnt.uni-hannover.de/index.php/s/PB8xTKspKZF7fyK/download/checkpoint0149.pth',
        #     map_location='cpu', check_hash=True)
        ckpt = torch.load(ckpt_path)
        self.model.load_state_dict(ckpt['model'])
        self.model = self.model.cuda()
        self.model.eval()

        # Some transformation functions
        self.transform = T.Compose([
            T.Resize(800),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    # for output bounding box post-processing
    def box_cxcywh_to_xyxy(self, x):
        x_c, y_c, w, h = x.unbind(1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
             (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=1)

    def rescale_bboxes(self, out_bbox, size):
        img_w, img_h = size
        b = self.box_cxcywh_to_xyxy(out_bbox)
        b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
        return b

    def __call__(self, orig_img):
        im = Image.fromarray(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
        # print(im.size)
        # print(self.transform(im).shape)
        img = self.transform(im).unsqueeze(0)
        img = img.cuda()

        with torch.no_grad():
            # propagate through the model
            outputs = self.model(img)
            # print(outputs.keys())
            # print(outputs['pred_logits'].shape)

            probas = outputs['rel_logits'].softmax(-1)[0, :, :-1]
            probas_sub = outputs['sub_logits'].softmax(-1)[0, :, :-1]
            probas_obj = outputs['obj_logits'].softmax(-1)[0, :, :-1]
            
            # probas = outputs['rel_logits'].softmax(-1)[0, :, 0:]
            # probas_sub = outputs['sub_logits'].softmax(-1)[0, :, 0:]
            # probas_obj = outputs['obj_logits'].softmax(-1)[0, :, 0:]

            # keep only predictions with >0.3 confidence
            keep = torch.logical_and(probas.max(-1).values > self.obj_thresh,
                                     torch.logical_and(probas_sub.max(-1).values > self.sbj_thresh,
                                                       probas_obj.max(-1).values > self.rel_thresh))

            # convert boxes from [0; 1] to image scales
            sub_bboxes_scaled = self.rescale_bboxes(outputs['sub_boxes'][0, keep].cpu(), im.size)
            obj_bboxes_scaled = self.rescale_bboxes(outputs['obj_boxes'][0, keep].cpu(), im.size)

            keep_queries = torch.nonzero(keep, as_tuple=True)[0].cpu()
            indices = torch.argsort(-probas[keep_queries].max(-1)[0] * probas_sub[keep_queries].max(-1)[0] * probas_obj[keep_queries].max(-1)[0])[:self.top_k].cpu()
            keep_queries = keep_queries[indices]
            sub_bboxes_scaled = sub_bboxes_scaled[indices]
            obj_bboxes_scaled = obj_bboxes_scaled[indices]

            im_w, im_h = im.size

            show_img = np.copy(orig_img)

            triplets = []
            for idx, (sxmin, symin, sxmax, symax), (oxmin, oymin, oxmax, oymax) in \
                    zip(keep_queries, sub_bboxes_scaled, obj_bboxes_scaled):

                # ここで，msgを作る
                if CLASSES[probas_obj[idx].argmax()] == "room":
                    continue
                sub_info = self.save_object_info(idx, probas_sub[idx], sxmin, symin, sxmax, symax)
                obj_info = self.save_object_info(idx, probas_obj[idx], oxmin, oymin, oxmax, oymax)
                rel_info = self.save_relation_info(probas[idx])

                triplets.append([sub_info, rel_info, obj_info])

                # Visualization
                sxmin, symin, sxmax, symax = map(int, (sxmin, symin, sxmax, symax))
                oxmin, oymin, oxmax, oymax = map(int, (oxmin, oymin, oxmax, oymax))
                cv2.rectangle(show_img, (sxmin, symin), (sxmax, symax), color=(255, 0, 0), thickness=3)
                cv2.putText(show_img,
                            text=sub_info["name"],
                            org=((sxmin + sxmax) // 2, (symin + symax) // 2),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=1.0,
                            color=(255, 0, 0),
                            thickness=2,
                            lineType=cv2.LINE_4)
                cv2.rectangle(show_img, (oxmin, oymin), (oxmax, oymax), color=(0, 0, 255), thickness=3)
                cv2.putText(show_img,
                            text=obj_info["name"],
                            org=((oxmin + oxmax) // 2, (oymin + oymax) // 2),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=1.0,
                            color=(0, 0, 255),
                            thickness=2,
                            lineType=cv2.LINE_4)
                cv2.arrowedLine(show_img, (sxmin, symin), (oxmin, oymin), (0, 255, 0), thickness=3, tipLength=0.1)
                cv2.putText(show_img,
                            text=rel_info["name"],
                            org=((sxmin + oxmin) // 2, (symin + oymin) // 2),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=1.0,
                            color=(0, 255, 0),
                            thickness=2,
                            lineType=cv2.LINE_4)

            return triplets, show_img

    def save_object_info(self, idx, probas, xmin, ymin, xmax, ymax):
        class_id = probas.argmax()
        prob = probas[class_id]
        info = {}
        info["class_id"] = int(class_id)-1
        info["confidence"] = float(prob)
        info["name"] = str(CLASSES[class_id])
        info["xywh"] = list(map(float, [xmin, ymin, xmax - xmin, ymax - ymin]))
        return info

    def save_relation_info(self, probas):
        class_id = probas.argmax()
        prob = probas[class_id]
        info = {}
        info["relation_id"] = int(class_id.item())-1
        info["confidence"] = float(prob.item())
        info["soft_confidence"] = [float(p.item()) for p in probas][1:]
        info["name"] = str(REL_CLASSES[class_id])
        return info
