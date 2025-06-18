# standard library
import json, os, math, random, math
from argparse import ArgumentParser
from pathlib import Path
from typing import Tuple, Literal, List
from copy import deepcopy
from collections import defaultdict

# external packages
import torch, cairosvg
from torchvision.datasets import CocoDetection as CocoDetection
import matplotlib.pyplot as plt
from graphviz import Graph
from tqdm import tqdm
import numpy as np
from sklearn.metrics import auc

# local project modules
from csard_utils import ConceptGeneralization

random.seed(42)
np.random.seed(42)

# draw scene graph
def draw_graph(tpls, save_path):
    # init file name
    save_path = str(save_path).replace('#','_')
    save_path_svg = save_path + '.svg'
    save_path_png = save_path + '.png'

    # set graph style
    G = Graph('G', engine='neato', format='svg')
    G.attr(splines='true')
    G.attr(overlap='false')
    G.attr(nodesep='2.0', ranksep='2.0')

    # set node style and edge style
    G.attr(nodesep='1.5', ranksep='1.5', sep='+50')
    G.attr('node', shape='circle', style='filled', fillcolor='#E8F6F3', color='#6FC3B2', 
           fontcolor='black', fontsize='10', fontname='Arial', margin='0.02')
    G.attr('edge', color='#F4A261', fontcolor='black', fontsize='8', fontname='Arial', 
           labelfloat='false')

    # summary the edges' information
    summary = defaultdict(lambda: defaultdict(int))
    for tpl in tpls:
        obj1_name, rel_name, obj2_name = tpl.name
        if tpl.concept_pair:
            key = frozenset(tpl.concept_pair)
            summary[key][rel_name] += 1
        else:
            key = frozenset([obj1_name, obj2_name])
            summary[key][rel_name] += 1

    # add the relationships of each objecty pair into to the graph
    for (obj1_name, obj2_name), rels in summary.items():
        wrapped_label = ""
        for rel_name, num in rels.items():
            wrapped_label += "{}x{}\l".format(rel_name, num)
        wrapped_label.rstrip("\l")
        G.edge(obj1_name, obj2_name, xlabel=wrapped_label)

    # draw graph and save
    G.render(save_path, view=False)
    cairosvg.svg2png(url=save_path_svg, write_to=save_path_png, dpi=300)
    os.remove(save_path)
    os.remove(save_path_svg)

class Triplet():
    def __init__(self, name: Tuple[str, str,str], count:  int, 
                 confidence: float, src: str, ano_score: float = None, 
                 concept_pair: Tuple[str, str] = None):
        self.name = name
        self.count = count
        self.confidence = confidence
        self.src = src
        self.ano_score = ano_score
        self.concept_pair = concept_pair

    def __str__(self):
        output = f'name: {self.name}, anomalous score: {self.ano_score:.7f}, '
        output += f'source image: {self.src}, concept_pair:{self.concept_pair}'
        return output

class Counter():
    def __init__(self, rel_classes, K_soft=None):
        self.tpl_summary = defaultdict(lambda: {'count': 0, 'confidences': [], 'srcs': []})
        self.rel_classes = rel_classes
        self.K_soft = K_soft

    def reset_summary(self):
        self.tpl_summary = defaultdict(lambda: {'count': 0, 'confidences': [], 'srcs': []})

    def get_summary(self):
        return self.tpl_summary
    
    # add the information of a triplet into the summary
    def _add_info(self, tpl_name: Tuple[str, str, str], count=0, confidence=None, src=None):
        self.tpl_summary[tpl_name]['count'] += count
        if confidence:
            self.tpl_summary[tpl_name]['confidences'].append(confidence)
        if src:
            self.tpl_summary[tpl_name]['srcs'].append(src)

    # Because confidence matrix and number matrix are sparse matrix, so we implement as a dict()
    # hard count: only count 1 relationship for each tpl, 
    # count into self.tpl_summary
    def hard_counting(self, tpl):
        obj1, rel, obj2 = tpl
        obj1_name, obj2_name, rel_name = obj1['name'], obj2['name'], rel['name']

        confidence = obj1['confidence'] * rel['confidence'] * obj2['confidence']
        # add the triplet into summary and count it
        self._add_info(tpl_name=(obj1_name, rel_name, obj2_name),
                                 count=1, confidence=confidence, src=rel["src"])

    # soft count: count more than one relationships for each tpl (based on soft confidence score),
    # count into self.tpl_summary
    def soft_counting(self, tpl):

        # get name
        obj1, rel, obj2 = tpl
        obj1_name, obj2_name = obj1['name'], obj2['name']

        # get confidence score
        confidence = obj1['confidence'] * rel['confidence'] * obj2['confidence']
        soft_confidence = np.array(rel["soft_confidence"]) * obj1['confidence'] * obj2['confidence']
        
        # filter topk score
        topk_idxs = np.argpartition(soft_confidence, -self.K_soft)[-self.K_soft:]

        # summary
        # add the triplet into summary
        self._add_info(tpl_name=(obj1_name, rel['name'], obj2_name),
                               count=0, confidence=confidence, src=rel["src"])
        # soft counting the top k triplet with the highest confidence score
        for topk_idx in topk_idxs:
            rel_name = self.rel_classes[topk_idx]
            self._add_info(tpl_name=(obj1_name, rel_name, obj2_name),count=1)

class Counting_SARD():
    def __init__(self, args, obj_classes, rel_classes, consider_rarity=True):
        self.args = args
        self.obj_classes = obj_classes
        self.rel_classes = rel_classes
        if consider_rarity:
            fg_matrix = self._vg_get_statistics('dataset/visual_genome')
            self.rarity_matrix = self._calculate_rarity(fg_matrix)

    def __call__(self, enhanced = False, ablation_study = False):
        Evaluator = SARD_evaluator(args = self.args)
        CG = ConceptGeneralization(M = self.args.M, tau = self.args.tau, draw = self.args.draw)
        for imgset_name, sg_names in tqdm(sorted(imgset_config.items())):
            sg_paths = [f'output_{self.args.backbone}/{args.scene_name}/scene_graph/{sg_name}.json' for sg_name in sg_names]
            
            # init output dir
            imgset_vis_graph_dir = vis_graph_dir/imgset_name.replace('#','_')
            imgset_cg_history_dir = cg_history_dir/imgset_name.replace('#','_')
            imgset_vis_graph_dir.mkdir(exist_ok=True, parents=True)
            imgset_cg_history_dir.mkdir(exist_ok=True, parents=True)

            # get groud truth of this image set
            gt = ground_truth[imgset_name]
            print(f'ground truth of {imgset_name}: {gt}')
            if gt != [['bag', 'on', 'table'], ['bag', 'on', 'desk']]:
                continue

            if not enhanced:
                # hard counting SARD
                summarizedTpls, tpls = self.counting(sg_paths, type='hard')

                # compute the anomalous score and sort
                tpls = self.anoScoring(tpls)
                # Get ranking and store the ranking
                Evaluator.add_anoTplRank(gt, tpls, imgset_name, 'hard')
                Evaluator.add_anoImgAcc(tpls, 'hard')
            
            else: # Enhanced C-SARD
                # soft counting SARD
                soft_summarizedTpls, _ = self.counting(sg_paths, type='soft')
                obj_set = {obj for obj1, _, obj2 in soft_summarizedTpls for obj in (obj1, obj2)}
                obj_set = CG.remove_minor_obj(obj_set, cg_history_dir)

                # soft counting SARD + Noisy normal relationship reduction
                soft_summarizedTpls = CG.get_major_tpl(obj_set, soft_summarizedTpls)
                tabGroupObj, tabObjGroup = CG.get_concept_table(obj_set, 
                                cg_history_dir, soft_summarizedTpls)
                soft_tpls_NR = self.concept_counting(soft_summarizedTpls, tabGroupObj)
                # print(tabObjGroup)
                
                # soft counting SARD + Noisy normal relationship reduction + rarity adjustment
                soft_tpls_RA_NR = self.rarity_adjustment(soft_tpls_NR)

                soft_tpls_RA_NR = self.anoScoring(soft_tpls_RA_NR)
                Evaluator.add_anoTplRank(gt, soft_tpls_RA_NR, imgset_name, 'soft_RA_NR')
                Evaluator.add_anoImgAcc(soft_tpls_RA_NR, 'soft_RA_NR')

                if ablation_study:
                    # hard counting SARD
                    summarizedTpls, tpls = self.counting(sg_paths, type='hard')
                     # hard counting SARD + rarity adjustment
                    tpls_RA = self.rarity_adjustment(tpls)

                    # concept(group)-object table by Concept Generalization
                    obj_set = {obj for obj1, _, obj2 in summarizedTpls for obj in (obj1, obj2)}
                    obj_set = CG.remove_minor_obj(obj_set, cg_history_dir)
                    summarizedTpls = CG.get_major_tpl(obj_set, summarizedTpls)
                    tabGroupObj, tabObjGroup = CG.get_concept_table(obj_set, 
                                                                    cg_history_dir, 
                                                                    summarizedTpls)

                    # hard counting SARD + Noisy normal relationship reduction
                    tpls_NR = self.concept_counting(summarizedTpls, tabGroupObj)

                    # hard counting SARD + Noisy normal relationship reduction + rarity adjustment                            
                    tpls_RA_NR = self.rarity_adjustment(tpls_NR)

                    # compute the anomalous score and sort
                    tpls = self.anoScoring(tpls)
                    tpls_RA = self.anoScoring(tpls_RA)
                    tpls_NR = self.anoScoring(tpls_NR)
                    tpls_RA_NR = self.anoScoring(tpls_RA_NR)

                    # Get ranking and store the ranking
                    Evaluator.add_anoTplRank(gt, tpls, imgset_name, 'hard')
                    Evaluator.add_anoTplRank(gt, tpls_RA, imgset_name, 'hard_RA')
                    Evaluator.add_anoTplRank(gt, tpls_RA_NR, imgset_name, 'hard_RA_NR')
                    Evaluator.add_anoImgAcc(tpls, 'hard')
                    Evaluator.add_anoImgAcc(tpls_RA, 'hard_RA')
                    Evaluator.add_anoImgAcc(tpls_RA_NR, 'hard_RA_NR')

                    # draw summarized scene graph
                    save_path = vis_graph_dir / imgset_name / 'merged_sg'
                    draw_graph(tpls, save_path)
                    save_path = vis_graph_dir / imgset_name / 'concept_G'
                    draw_graph(soft_tpls_RA_NR, save_path)

        # get result
        results = Evaluator.get_results()
        output = ""
        for exp_setting in results:
            result = results[exp_setting]
            output += f"exp: {exp_setting}"
            for metric in result:
                output += f", {metric} = {result[metric]:.3f}"
            output += "\n"
        print(output)

    # this function was reference to
    # https://github.com/suprosanna/relationformer/blob/75c24f61a81466df8f40c498e5f7aae3edd5ac6b/datasets/get_dataset_counts.py#L9
    def _vg_get_statistics(self, pretrained_data_folder, split='train'):
        """
        Get counts of all of the relations. Used for modeling directly P(rel | o1, o2)
        :param train_data:
        :return:
        """

        ann_file = os.path.join(pretrained_data_folder, f"{split}.json")
        img_folder = os.path.join(pretrained_data_folder, "images")
        train_data = CocoDetection(img_folder, ann_file)

        with open(f"{pretrained_data_folder}/rel.json", "r") as f:
            rel = json.load(f)
        rel_categories = rel["rel_categories"][1:]
        rel = rel[split]

        num_classes = len(train_data.coco.cats)
        num_predicates = len(rel_categories)

        fg_matrix = np.zeros(
            (num_classes + 1,
             num_classes + 1,
             num_predicates,
            ), dtype=np.int64,
        )

        for idx in tqdm(range(len(train_data))):
            image_id = train_data.ids[idx]
            target = train_data.coco.loadAnns(train_data.coco.getAnnIds(image_id))
            gt_classes = np.array(list(map(lambda x: x["category_id"], target)))
            rels = rel[str(image_id)]
            gt_indices = np.array(torch.Tensor(rels).T, dtype="int64")
            gt_indices[-1, :] -= 1

            # foreground
            o1o2 = gt_classes[gt_indices[:2, :]].T
            for (o1, o2), gtr in zip(o1o2, gt_indices[2]):
                fg_matrix[o1 - 1, o2 - 1, gtr] += 1

        return fg_matrix[:-1, :-1, :]

    # loading all the tpls
    def _load_tpls_from_sgs(self, sg_paths):
        total_triplets = []
        for sg_path in sg_paths:
            with open(sg_path, 'r') as file:
                triplets = json.load(file)[:self.args.n_max]
            for i in range(len(triplets)):
                triplets[i][1]["src"] = Path(sg_path).stem
            total_triplets = total_triplets + triplets
        return total_triplets

    def rarity_adjustment(self, tpls):
        tpls_RA = []
        for tpl in tpls:
            obj1_idx = self.obj_classes.index(tpl.name[0])
            rel_idx = self.rel_classes.index(tpl.name[1])
            obj2_idx = self.obj_classes.index(tpl.name[2])
            rarity = self.rarity_matrix[obj1_idx, obj2_idx, rel_idx]
            # if the triplet is unreliable (have not been appear in the pretrained dataset), remove it!
            if tpl.confidence*rarity != 0:
                new_tpl = deepcopy(tpl)
                new_tpl.confidence = new_tpl.confidence*rarity
                tpls_RA.append(new_tpl)
        return tpls_RA

    def counting(self, sg_paths, type='hard'):
        # Merge all the tpl and its source image name
        triplets = self._load_tpls_from_sgs(sg_paths)

        # Summary the relation information of each object pairs from total tpls
        counter = Counter(rel_classes=self.rel_classes, K_soft=self.args.K_soft)
        for tpl in triplets:
            obj1_name, obj2_name = tpl[0]['name'], tpl[2]['name']
            if obj1_name == obj2_name:
                continue

            if type == 'hard':
                counter.hard_counting(tpl)
            elif type == 'soft':
                counter.soft_counting(tpl)
            else:
                raise ValueError("counting type should 'hard' or 'soft'")

        # Sort by number of relationships
        tpl_summary = counter.get_summary()
        tpls = []
        for (obj1, rel, obj2), tpl_info in tpl_summary.items():
            for confidence, src in zip(tpl_info['confidences'], tpl_info['srcs']):
                tpl = Triplet(name = (obj1, rel, obj2),
                              count = tpl_info['count'],
                              confidence = confidence,
                              src = src)
                tpls.append(tpl)

        return tpl_summary, tpls

    def concept_counting(self, summarizedTpls, tabGroupObj):
        concept_rel_summary = defaultdict(lambda: {'count': 0, 'obj_rel_info': {}})
        for (obj1, rel, obj2), rel_info in summarizedTpls.items():
            # C1 = subject concept, C2 = object concept
            C1, C2 = tabGroupObj[obj1], tabGroupObj[obj2]
            if C1 != C2: # only consider the relationships between different groups
                concept_rel_summary[(C1, rel, C2)]['count'] += rel_info['count']
                concept_rel_summary[(C1, rel, C2)]['obj_rel_info'][(obj1, obj2)] = rel_info

        # Sort by number of relationships
        tpls_HCG = []
        for (C1, rel, C2), concept_rel_info in concept_rel_summary.items():
            for (obj1, obj2), obj_rel_info in concept_rel_info["obj_rel_info"].items():
                for confidence, src in zip(obj_rel_info['confidences'], obj_rel_info['srcs']):
                    tpl = Triplet(name = (obj1, rel, obj2),
                                  count = concept_rel_info['count'],
                                  confidence = confidence,
                                  src = src, concept_pair=(C1,C2))
                    tpls_HCG.append(tpl)

        return tpls_HCG

    def _calculate_rarity(self, x):
        x = x.astype(float)
        rarity = np.where(x >= 1, 1.0 / x, 0.0)
        return rarity

    # compute the anomalous score and sort
    def anoScoring(self, tpls):
        ano_tpls = []
        for tpl in tpls:
            ano_score = 1.0/math.exp(tpl.count) + tpl.confidence
            tpl.ano_score = ano_score
            ano_tpls.append(tpl)
        ano_tpls = sorted(ano_tpls, key=lambda tpl:tpl.ano_score, reverse=True)
        return ano_tpls


class SARD_evaluator:
    def __init__(self, args):
        self.args = args
        self.rankBank = defaultdict(list)
        self.img_ranks_bank = defaultdict(list)
        self.img_acc_bank = defaultdict(list)
        self.results = defaultdict(dict)
        self.ano_labels = []
        self.result_save_dir = Path('output') / args.scene_name / f'result_N{args.N}'
        self.result_save_dir.mkdir(exist_ok=True, parents=True)
            
    def add_anoTplRank(self, ground_truth:List[List], ranked_tpls:List[Triplet], src_name:str, exp:str):
        rank = -1
        for i, tpl in enumerate(ranked_tpls, 1):
            print("{}: ranking {}".format(exp, i))
            print(tpl)
            if list(tpl.name) in ground_truth and src_name == tpl.src:
                rank = i
                # break
            if i == 100:
                break
        self.rankBank[exp].append(rank)
        print("{}: ranking {}".format(exp, rank))
        print(tpl)

    def add_anoImgAcc(self, tpls:List[Triplet], exp:str): 
        # exp: experimance setting
        imgScoreDict = self._get_img_ano_score(tpls)
        mostAnoImgName, _ = max(imgScoreDict.items(), key=lambda x: x[1])
        acc = int("1#" in mostAnoImgName)
        self.img_acc_bank[exp].append(acc)

    def _recall_at_k(self, exp:str, k):
        ranks = np.array(self.rankBank[exp])
        return np.sum((ranks <= k) & (ranks > 0)) / len(ranks)

    def _get_imgLevel_result(self):
        plt.figure()
        for exp_setting in self.img_acc_bank:
            img_accs = self.img_acc_bank[exp_setting]
            acc = np.sum(img_accs)/len(img_accs)
            self.results[exp_setting]['acc'] = acc

    def get_results(self):
        self._get_imgLevel_result()
        self._get_relLevel_result()
        return self.results

    def _get_relLevel_result(self, k_range = [1, 100]):
        plt.figure()
        k_values = range(k_range[0], k_range[1] + 1)
        for exp in self.rankBank:
            # Calculate recall and AUC for each exp_setting
            recall_at_ks = [self._recall_at_k(exp, k) for k in k_values]
            auc_recall = auc(k_values, recall_at_ks)
            
            # Store Results
            self.results[exp]['auc_recall'] = auc_recall
            self.results[exp]['recall_1'] = recall_at_ks[0]
            
            # Plot
            exp = exp.replace('_',' + ')
            plt.plot(k_values, recall_at_ks, marker=',', label=f'{exp}: AUC = {auc_recall:.2f}')

        # Customize the plot with larger text sizes
        plt.axhline(y=1, color='black', linestyle='--', linewidth=1)
        plt.xlabel('k', fontsize=18)
        plt.ylabel('Recall@k', fontsize=18)
        plt.xlim(k_range)
        plt.ylim(0, 1.5)
        plt.title('Recall@k Curve for Multiple Exp Settings', fontsize=18)
        plt.legend(fontsize=18,loc = "upper right")
        plt.grid(True)

        # # Save the figure as PDF with high resolution
        # save_path = os.path.join(str(save_dir), 'auc_recall.pdf')
        # plt.savefig(save_path, format='pdf', dpi=300)
        # plt.close()

        # Save the figure as PDF with high resolution
        save_path = os.path.join(str(self.result_save_dir), 'auc_recall.png')
        plt.savefig(save_path, format='png', dpi=300)
        plt.close()
        
    def _get_img_ano_score(self, tpls:List[Triplet]):
        imgTplBank = defaultdict(list)
        imgScoreDict = dict()
        for tpl in tpls:
            imgTplBank[tpl.src].append(tpl)

        # compute image's anomalous score
        for img_name, tpls in imgTplBank.items():
            sum_score = sum(tpl.ano_score for tpl in tpls)
            imgScoreDict[img_name] = sum_score/len(tpls)

        return imgScoreDict

def create_imgset_config(args):
    sg_dir = Path(f'output_{args.backbone}/{args.scene_name}/scene_graph')
    
    # norm_sg_paths: normal scene graph paths
    # ano_sg_paths: anomalous scene graph paths
    sg_paths = [str(sg_path) for sg_path in sg_dir.glob("*.json")]
    assert len(sg_paths) > 0, "no image is given."
    norm_sg_paths = sorted([sg_path for sg_path in sg_paths if '0#' in sg_path])
    ano_sg_paths = sorted([sg_path for sg_path in sg_paths if '1#' in sg_path])

    # split dataset into mutiple image set
    # each image set contain [normal images] + [1 anomalous image]
    imgset_config = {}
    for ano_sg_path in tqdm(sorted(ano_sg_paths)):
        random_norm_sg_paths = random.sample(norm_sg_paths, args.N-1)
        imgset_sg_paths = list(map(str, random_norm_sg_paths + [ano_sg_path]))
        imgset_sg_names = [Path(path).stem for path in imgset_sg_paths]
        imgset_config[Path(ano_sg_path).stem] = imgset_sg_names

    return imgset_config

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dataset_dir", help="image directory path", 
                        type=Path, default=None)
    parser.add_argument("--scene_name", help="dataset name",
                        type=str, choices=["office", "dining_room"], default=None)
    parser.add_argument("--backbone", help="backbone name",
                        type=str, choices=["reltr", "egtr"], default="egtr")
    parser.add_argument("--N", help="The number of images in an image set",
                        type=int, default=31)
    parser.add_argument("--K_soft", help="Soft counting for the top-K possible relationship", 
                        type=int, default=10)
    parser.add_argument("--n_max", help="The maximum number of selected triplets from an image", 
                        type=int, default=30)
    parser.add_argument("--draw", help="Visualize the process of noisy normal relationship or not", 
                        type=bool, default=True)
    parser.add_argument("--M", help="Maximum number of searched entries in ConceptNet", 
                        type=int, default=30)
    parser.add_argument("--tau", help="The threshold for defining a hub object", 
                        type=float, default=0.1)
    parser.add_argument("--enhanced", action="store_true", help="enhanced C-SARD")
    parser.add_argument("--ablation", action="store_true", help="Do ablation study")
    args = parser.parse_args()
    if args.N <= 1:
        parser.error("--N must be greater than 1.")

    # setting
    print("=== param ===")
    print(vars(args))
    
    # init input and output dir
    imgset_config_path = args.dataset_dir / args.scene_name / 'imgset_config' / f"imgset{args.N}_config.json"
    vis_graph_dir = Path(f'output_{args.backbone}/{args.scene_name}/vis_graph_imgset{args.N}')
    cg_history_dir = Path(f'output_{args.backbone}/{args.scene_name}/CG_history_{args.N}')
    gt_path = args.dataset_dir / args.scene_name / 'ground_truth.json'
    classes_path = "dataset/visual_genome/categories_dict.json"
    vis_graph_dir.mkdir(exist_ok=True, parents=True)
    cg_history_dir.mkdir(exist_ok=True, parents=True)
    
    # get image set configuration
    if os.path.exists(imgset_config_path):
        with open(imgset_config_path, 'r') as f:
            imgset_config = json.load(f)
    else:
        imgset_config = create_imgset_config(args)
        with open(imgset_config_path, 'w') as f:
            json.dump(imgset_config, f) # save imgset config

    # get ground truth
    with open(gt_path, 'r') as file:
        ground_truth = json.load(file)

    # load the class categories from the dataset
    with open(classes_path, 'r') as file:
        data = json.load(file)
        obj_classes = data["obj"]
        rel_classes = data["rel"]
    
    # Different backbones express category id differently, egtr ignores background
    if args.backbone == 'egtr': # exclude 'back ground'
        obj_classes = obj_classes[1:]
        rel_classes = rel_classes[1:]
    elif args.backbone == 'reltr':
        obj_classes = obj_classes[1:]
        rel_classes = rel_classes[1:]
    else:
        assert TypeError("Undefined backbone!!")

    CSARD = Counting_SARD(args, obj_classes, rel_classes)
    CSARD(enhanced = args.enhanced, ablation_study=args.ablation)