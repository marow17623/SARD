# EGTR
# Copyright (c) 2024-present NAVER Cloud Corp.
# Apache-2.0

# standard library
import os, json
from glob import glob
from pathlib import Path
from argparse import ArgumentParser

# external packages
import torch, cairosvg, cv2
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import numpy as np
from graphviz import Graph

# local project modules
from egtr.model.deformable_detr import DeformableDetrConfig, DeformableDetrFeatureExtractor
from egtr.model.egtr import DetrForSceneGraphGeneration
from egtr.util.box_ops import rescale_bboxes
from csard_utils import NMS_Adjecter

def argsort_desc(scores):
    """
    Returns the indices that sort scores descending in a smart way
    :param scores: Numpy array of arbitrary size
    :return: an array of size [numel(scores), dim(scores)] where each row is the index you'd
             need to get the score.
    """
    return np.column_stack(np.unravel_index(np.argsort(-scores.ravel()), scores.shape))

def save_object_info(class_id, prob, xmin, ymin, xmax, ymax, obj_classes):
    info = {}
    info["class_id"] = int(class_id)
    info["confidence"] = float(prob)
    info["name"] = str(obj_classes[class_id])
    info["xywh"] = list(map(float, [xmin, ymin, xmax - xmin, ymax - ymin]))
    return info

def save_relation_info(probas, rel_classes):
    info = {}
    class_id = probas.argmax()
    info["relation_id"] = int(class_id.item())
    info["confidence"] = float(probas[class_id].item())
    info["soft_confidence"] = [float(p.item()) for p in probas]
    info["name"] = str(rel_classes[class_id])
    return info

def inf_collate_fn(batch, feature_extractor):
    imgs = [item[0] for item in batch]
    pixel_values = [item[1] for item in batch]
    img_idxs = [item[2] for item in batch]
    encoding = feature_extractor.pad_and_create_pixel_mask(
        pixel_values, return_tensors="pt"
    )
    batch = {}
    batch["pixel_values"] = encoding["pixel_values"]
    batch["pixel_mask"] = encoding["pixel_mask"]
    return imgs, batch, img_idxs

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_list, feature_extractor, num_object_queries=100):
        self.image_list = image_list
        self.feature_extractor = feature_extractor
        self.num_object_queries = num_object_queries

    def __getitem__(self, idx):
        img_f = Image.open(self.image_list[idx])
        img = np.array(img_f)
        img_f.close()

        # preprocess image and target 
        # (converting target to DETR format, resizing + normalization of both image and target)
        encoding = self.feature_extractor(images=img, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze()  # remove batch dimension
        return img, pixel_values, idx
    
    def __len__(self):
        return len(self.image_list)

def draw_graph(triplets, save_path, using_number=False):
    save_path = str(save_path).replace('#','_')
    save_path_svg = save_path + '.svg'
    save_path_png = save_path + '.png'

    G = Graph('G', engine='neato', format='svg')
    G.attr(splines='true')   # Use curved splines for better edge distribution
    G.attr(overlap='false')    # Prevent node overlap
    G.attr(nodesep='2.0', ranksep='2.0')  # Adjust these values as needed

    # set node style and edge style
    G.attr(nodesep='1.5', ranksep='1.5', sep='+25')
    G.attr('node', shape='circle', style='filled', fillcolor='#E8F6F3', \
            color='#6FC3B2', fontcolor='black', fontsize='10', fontname='Heletica', margin='0.02')
    G.attr('edge', color='#F4A261', fontcolor='black', fontsize='8', fontname='Heletica', \
            labelfloat='false')

    tplCounts = {}
    pair_set = []
    for obj1, rel, obj2 in triplets:
        rel_name = rel['name']
        if using_number:
            obj1_name = obj1['name']+' '+str(obj1['number']), 
            obj2_name = obj2['name']+' '+str(obj2['number'])
        else:
            obj1_name, obj2_name = obj1['name'], obj2['name']

        if obj1_name == obj2_name:
            continue

        # count the number of each triplet type
        if ((obj1_name,obj2_name) not in tplCounts) or \
            (rel_name not in tplCounts[(obj1_name,obj2_name)]):
            tplCounts[(obj1_name,obj2_name)] = {rel_name:0}
        tplCounts[(obj1_name,obj2_name)][rel_name] += 1

        if {obj1_name,obj2_name} not in pair_set:
            pair_set.append({obj1_name,obj2_name})

    # create the summarized scene graph
    for obj1_name, obj2_name in pair_set:
        wrapped_label = ""
        if (obj1_name, obj2_name) in tplCounts:
            for rel_name, tplCount in tplCounts[(obj1_name, obj2_name)].items():
                wrapped_label += "{}x{}\l".format(rel_name, tplCount)
        if (obj2_name, obj1_name) in tplCounts:
            for rel_name, tplCount in tplCounts[(obj2_name, obj1_name)].items():
                wrapped_label += "{}x{}\l".format(rel_name, tplCount)
        wrapped_label.rstrip("\l")
        G.edge(obj1_name, obj2_name, xlabel=wrapped_label)

    # draw the summarized scene graph and save
    G.render(save_path, view=False)
    cairosvg.svg2png(url=save_path_svg, write_to=save_path_png, dpi=300)
    os.remove(save_path)
    os.remove(save_path_svg)
    
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--scene_name", help="dataset name",
                        type=str, choices=["office", "dining_room"], default=None)
    parser.add_argument("--image", help="image file path", type=Path, default=None)
    parser.add_argument("--images", help="image directory path", type=Path, default=None)
    parser.add_argument("--dataset_dir", help="dataset directory path", type=Path, default=None)
    parser.add_argument("--artifact_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--sbj_thresh", help="threshold for subject", type=float, default=0.2) # 0.2
    parser.add_argument("--obj_thresh", help="threshold for object", type=float, default=0.2) # 0.2
    parser.add_argument("--rel_thresh", help="threshold for relation", type=float, default=1e-6) # 1e-6
    parser.add_argument("--top_k", help="the number of maximum outputs", type=int, default=100)
    parser.add_argument("--draw", action="store_true", help="draw image")
    args = parser.parse_args()

    if args.artifact_path == None:
        args.artifact_path = Path(f'pretrained_weight/egtr')
    if args.output_dir == None:
        args.output_dir = Path(f'output_egtr/{args.scene_name}')
    if args.images == None and args.dataset_dir:
        args.images = args.dataset_dir / args.scene_name / 'img'
    args.output_dir.mkdir(exist_ok=True, parents=True)

    output_img_dir = args.output_dir / 'show_img'
    output_sg_dir = args.output_dir / 'scene_graph'
    output_vis_dir = args.output_dir / 'vis_scene_graph'
    output_img_dir.mkdir(exist_ok=True, parents=True)
    output_sg_dir.mkdir(exist_ok=True, parents=True)
    output_vis_dir.mkdir(exist_ok=True, parents=True)

    num_labels = 150  # 150 categories in VG
    images = []
    if args.image:
        images.append(args.image)
    elif args.images:
        for imgp in args.images.glob("*.jpg"):
            images.append(imgp)

    if len(images) == 0:
        assert TypeError("no image is given.")
    
    # load categories inforamation
    vg_classes_json = "dataset/visual_genome/categories_dict.json"
    with open(vg_classes_json, 'r') as file:
        data = json.load(file)
        obj_classes = data["obj"][1:]
        rel_classes = data["rel"][1:]

    # feature extractor
    feature_extractor = DeformableDetrFeatureExtractor.from_pretrained(
        "SenseTime/deformable-detr", size=800, max_size=1333
    )

    # create dataset
    test_dataset = CustomDataset(
        image_list=images,
        feature_extractor=feature_extractor,
    )
    test_dataloader = DataLoader(
        test_dataset,
        collate_fn=lambda x: inf_collate_fn(x, feature_extractor),
        batch_size=1,
        pin_memory=True,
        num_workers=0 ### ,4
        ####,persistent_workers=True
    )

    # load model
    config = DeformableDetrConfig.from_pretrained(f"{args.artifact_path}")
    config.logit_adjustment = False
    config.logit_adj_tau = 0.3

    model = DetrForSceneGraphGeneration.from_pretrained(
        "SenseTime/deformable-detr", config=config, ignore_mismatched_sizes=True
    )
    ckpt_path = sorted(
        glob(f"{args.artifact_path}/checkpoints/epoch=*.ckpt"),
        key=lambda x: int(x.split("epoch=")[1].split("-")[0]),
    )[-1]
    state_dict = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    for k in list(state_dict.keys()):
        state_dict[k[6:]] = state_dict.pop(k)  # "model."

    model.load_state_dict(state_dict)
    model.cuda()
    model.eval()
    
    print("=== start ===")
    for imgs, batch, img_idxs in tqdm(test_dataloader):
        outputs = model(
            pixel_values=batch["pixel_values"].cuda(),
            pixel_mask=batch["pixel_mask"].cuda(),
            output_attentions=False,
            output_attention_states=True,
            output_hidden_states=True,
        )
        for i in range(len(imgs)):
            img_idx = img_idxs[i]
            imgp = test_dataset.image_list[img_idx]

            img = imgs[i]
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            pred_logits = outputs["logits"][i]
            obj_scores, pred_classes = torch.max(
                pred_logits.softmax(-1)[:, :num_labels], -1
            )
            sub_ob_scores = torch.outer(obj_scores, obj_scores)
            sub_ob_scores[
                torch.arange(pred_logits.size(0)), torch.arange(pred_logits.size(0))
            ] = 0.0  # prevent self-connection

            pred_boxes = outputs["pred_boxes"][i]
            pred_rel = torch.clamp(outputs["pred_rel"][i], 0.0, 1.0)
            if "pred_connectivity" in outputs:
                pred_connectivity = torch.clamp(outputs["pred_connectivity"][i], 0.0, 1.0)
                pred_rel = torch.mul(pred_rel, pred_connectivity)
            
            triplet_scores = torch.mul(pred_rel.max(-1)[0], sub_ob_scores)
            
            pred_rel_inds = argsort_desc(triplet_scores.cpu().detach().clone().numpy())
            rel_scores = (
                pred_rel.cpu().detach().clone().numpy()[pred_rel_inds[:, 0], pred_rel_inds[:, 1]]
            )  # [pred_rels, 50]

            pred_entry = {
                "pred_boxes": rescale_bboxes(
                    pred_boxes.cpu(), (img.shape[1], img.shape[0])
                )
                .detach()
                .clone()
                .numpy(),
                "pred_classes": pred_classes.detach().cpu().clone().numpy(),
                "obj_scores": obj_scores.detach().cpu().clone().numpy(),
                "pred_rel_inds": pred_rel_inds,
                "rel_scores": rel_scores,
            }

            for j, box in enumerate(pred_entry["pred_boxes"]):
                if pred_entry["obj_scores"][j] < args.obj_thresh:
                    continue
                x1, y1, x2, y2 = map(int, box)
                colors = np.random.uniform(0, 255, size=(len(obj_classes), 3))
                cv2.rectangle(img, (x1, y1), (x2, y2), colors[pred_entry["pred_classes"][j]], 5)
                cv2.putText(img,
                            text=f'{obj_classes[pred_entry["pred_classes"][j]]} {pred_entry["obj_scores"][j]:.2f}',
                            org=(x1+10, y1+10),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.5,
                            color=colors[pred_entry["pred_classes"][j]],
                            thickness=1,
                            lineType=cv2.LINE_4)
            
            # filter out the low confident score
            triplets = []
            img_triplets_dict = {}
            for j, rel in enumerate(pred_entry["pred_rel_inds"]):
                rel_class = np.argmax(
                    pred_entry["rel_scores"][j], -1
                )
                if pred_entry["rel_scores"][j][rel_class] < args.rel_thresh:
                    continue
                s, o = rel
                if pred_entry["obj_scores"][s] < args.sbj_thresh or pred_entry["obj_scores"][o] < args.obj_thresh:
                    continue
                x1, y1, x2, y2 = map(int, pred_entry["pred_boxes"][s])
                x3, y3, x4, y4 = map(int, pred_entry["pred_boxes"][o])

                s_class = pred_entry["pred_classes"][s]
                o_class = pred_entry["pred_classes"][o]
                sub_info = save_object_info(s_class, pred_entry["obj_scores"][s], x1, y1, x2, y2, obj_classes)
                obj_info = save_object_info(o_class, pred_entry["obj_scores"][o], x3, y3, x4, y4, obj_classes)
                rel_info = save_relation_info(pred_entry["rel_scores"][j], rel_classes)
                triplets.append([sub_info, rel_info, obj_info])
                
                cv2.arrowedLine(img, (x1, y1), (x3, y3), (0, 0, 255), 1)
                cv2.putText(img,
                            text=f'{rel_classes[rel_class]} {pred_entry["rel_scores"][j][rel_class]:.2f}',
                            org=((x1+x3)//2, (y1+y3)//2),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.5,
                            color=(0, 0, 255),
                            thickness=1,
                            lineType=cv2.LINE_4)

            if args.draw:
                output_img_path = output_img_dir / imgp.name
                cv2.imwrite(str(output_img_path), img)
            
            print("num of triplets : {}".format(len(triplets)))

            # Do NMS for objects
            nms_adjecter = NMS_Adjecter(obj_classes)
            triplets, nms_objs = nms_adjecter(triplets)
            triplets = triplets[:args.top_k]
            output_sg_path = output_sg_dir / (imgp.stem + ".json")
            with open(str(output_sg_path), "w") as fout:
                json.dump(triplets, fout)

            print("num of non-duplicate triplets : {}".format(len(triplets)))

            if args.draw:
                output_vis_path = output_vis_dir / (imgp.stem+'_top100')
                draw_graph(triplets[:100], output_vis_path)
                output_vis_path = output_vis_dir / (imgp.stem+'_top50')
                draw_graph(triplets[:50], output_vis_path)
                output_vis_path = output_vis_dir / (imgp.stem+'_top30')
                draw_graph(triplets[:30], output_vis_path)