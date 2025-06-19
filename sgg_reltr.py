# EGTR
# Copyright (c) 2024-present NAVER Cloud Corp.
# Apache-2.0

# standard library
import json, os
from pathlib import Path
from argparse import ArgumentParser

# external packages
import torch, cv2, cairosvg
from tqdm import tqdm
from PIL import Image
import numpy as np
from graphviz import Graph

# local project modules
from reltr.reltr import RelTr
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
    class_id = probas.argmax()
    prob = probas[class_id]
    info = {}
    info["relation_id"] = int(class_id.item())
    info["confidence"] = float(prob.item())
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

    # draw graph and save
    G.render(save_path, view=False)
    cairosvg.svg2png(url=save_path_svg, write_to=save_path_png, dpi=300)
    os.remove(save_path)
    os.remove(save_path_svg)
    
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--scene_name", help="dataset name",
                        type=str, choices=["office", "dining_room"], default=None)
    parser.add_argument("--backbone", help="backbone name",
                        type=str, choices=["reltr"], default="reltr")
    parser.add_argument("--image", help="image file path", type=Path, default=None)
    parser.add_argument("--images", help="image directory path", type=Path, default=None)
    parser.add_argument("--dataset_dir", help="dataset directory path", type=Path, default=None)
    parser.add_argument("--artifact_path", type=Path, default=None)
    parser.add_argument("--output_dir", help="output directory path", type=Path, default=None)
    parser.add_argument("--sbj_thresh", help="threshold for subject", type=float, default=0.0) # 0.2
    parser.add_argument("--obj_thresh", help="threshold for object", type=float, default=0.0) # 0.2
    parser.add_argument("--rel_thresh", help="threshold for relation", type=float, default=0.0) # 1e-6# 0.0001
    parser.add_argument("--top_k", help="the number of maximum outputs", type=int, default=100)
    parser.add_argument("--draw", action="store_true", help="draw image")
    args = parser.parse_args()

    if args.artifact_path == None:
        args.artifact_path = Path(f'pretrained_weight/reltr/checkpoint0149.pth')
    if args.output_dir == None:
        args.output_dir = Path(f'output_{args.backbone}/{args.scene_name}')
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
    
    vg_classes_json = "dataset/visual_genome/categories_dict.json"
    with open(vg_classes_json, 'r') as file:
        data = json.load(file)
        obj_classes = data["obj"][1:]
        rel_classes = data["rel"][1:]

    model = RelTr(ckpt_path = args.artifact_path,
                  obj_thresh = args.obj_thresh, 
                  sbj_thresh = args.sbj_thresh, 
                  rel_thresh = args.rel_thresh, 
                  top_k = args.top_k)
    
    for img_idx, imgp in tqdm(enumerate(sorted(images))):
        img = cv2.imread(str(imgp))
        sg, show_img = model(img)
        
        if args.draw:
            output_img_path = output_img_dir / imgp.name
            cv2.imwrite(str(output_img_path), show_img)
            
        print("num of triplets : {}".format(len(sg)))

        # Do NMS for objects
        nms_adjecter = NMS_Adjecter(obj_classes)
        triplets, nms_objs = nms_adjecter(sg)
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