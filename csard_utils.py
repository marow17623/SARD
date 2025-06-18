import numpy as np
import requests, os, json
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm
import graphviz, cairosvg
from pathlib import Path

class NMS_Adjecter():
    def __init__(self, obj_classes, threshold=0.1):
        self.obj_classes = obj_classes
        self.threshold = threshold

    def nms(self, bboxes, scores):
        """
        :param bboxes: bounding boxes
        :param scores: confident score of object
        :param iou_thresh: IOU threshold
        :return:
        """
        iou_thresh = self.threshold
        x1, y1 = bboxes[:, 0], bboxes[:, 1]
        x2 = bboxes[:, 2] + x1
        y2 = bboxes[:, 3] + y1
        areas = (y2 - y1) * (x2 - x1)

        # Sort the bboxes from high to low according to confidence and get the index
        tpls = []
        index = scores.argsort()[::-1]
        while index.size > 0: # Keep looping until the detection box is not empty
            i = index[0]
            tpls.append(i)  # Add the one with the highest confidence to the result list

            # Calculate the IOU of other bounding boxes to this bounding box
            x11 = np.maximum(x1[i], x1[index[1:]])
            y11 = np.maximum(y1[i], y1[index[1:]])
            x22 = np.minimum(x2[i], x2[index[1:]])
            y22 = np.minimum(y2[i], y2[index[1:]])
            w = np.maximum(0, x22 - x11)
            h = np.maximum(0, y22 - y11)
            overlaps = w * h
            ious = overlaps / (areas[i] + areas[index[1:]] - overlaps)
            # Only keep indexes that satisfied the IOU threshold
            idx = np.where(ious <= iou_thresh)[0]
            index = index[idx + 1]  # Process remaining borders
        bboxes, scores = bboxes[tpls], scores[tpls]
        return bboxes, scores

    def detect_valid_iou(self, box1, box2):
        iou_thresh = self.threshold
        x1_1, y1_1, w1, h1 = box1
        x1_2, y1_2, w2, h2 = box2
        
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
        
        # Calculate the intersection area
        inter_x1, inter_y1 = max(x1_1, x1_2), max(y1_1, y1_2)
        inter_x2, inter_y2 = min(x2_1, x2_2), min(y2_1, y2_2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        
        # Calculate the areas of each box
        box1_area = w1 * h1
        box2_area = w2 * h2
        
        # Calculate the IoU
        iou = inter_area / float(box1_area + box2_area - inter_area)
        return iou >= iou_thresh
    
    def __call__(self, tpls):
        # collect all the object
        objs, nms_objs = [], []
        for obj1, rel, obj2 in tpls:
            objs.append(obj1)
            objs.append(obj2)

        # get the number of object types, pid: primary id
        obj_pids = {obj['class_id'] for obj in objs}
        
        # do NMS for each object types
        for obj_pid in obj_pids:
            scores, bboxes = [], []
            for obj in objs:
                if obj['class_id'] == obj_pid:
                    scores.append(obj['confidence'])
                    bboxes.append(obj['xywh'])
            nms_bboxes, nms_scores = self.nms(np.array(bboxes), np.array(scores))
            for i, (nms_bbox, nms_score) in enumerate(zip(nms_bboxes, nms_scores)):
                nms_objs.append(
                    {'class_id': obj_pid,
                    'number': i,
                    'confidence': float(nms_score),
                    'name': self.obj_classes[obj_pid],
                    'xywh':nms_bbox.tolist()}
                )
        del objs

        # Align objects' location based on NMS results
        for i, [obj1, rel, obj2] in enumerate(tpls):
            for nms_obj in nms_objs:
                if (self.detect_valid_iou(obj1['xywh'], nms_obj['xywh']) and 
                    obj1['class_id'] == nms_obj['class_id']):
                        tpls[i][0] = nms_obj
                if (self.detect_valid_iou(obj2['xywh'], nms_obj['xywh']) and 
                    obj2['class_id'] == nms_obj['class_id']):
                        tpls[i][2] = nms_obj

        # Remove duplicate relation between a object pair
        seen = []
        uni_tpls = []
        for tpl in tpls:
            [obj1, rel, obj2] = tpl
            tpl_id = [{'class_id': obj1['class_id'],'number': obj1['number']},
                      {'relation_id': rel['relation_id']},
                      {'class_id': obj2['class_id'],'number': obj2['number']}]
            if tpl_id not in seen:
                seen.append(tpl_id)
                uni_tpls.append(tpl)

        return uni_tpls, nms_objs

class ConceptGeneralization:
    def __init__(self, M:int, tau:float, draw:bool ):
        # Maximum number of searched entries in ConceptNet
        self.M = M
        # Visualize the process of noisy normal relationship or not
        self.draw = draw
        # The threshold for defining a hub object
        self.tau = tau
    
    # Remove the objects which have a PartOf relationship with other objects
    def remove_minor_obj(self, objSet, output_dir):
        # Initialize the plot for visualization
        G = self._init_gv()
        for obj in objSet:
            G.node(obj)

        # remove the objects which have a PartOf relationship with other objects 
        # (refer to ConceptNet) and draw their relationship
        majorObjSet = list(objSet).copy()
        for obj in objSet:
            # search ConceptNet using 'PartOf' relationship
            conceptCache = Path(f'concept_cache/M{self.M}/PartOf/{obj}.json')
            conceptCache.parent.mkdir(parents=True,exist_ok=True)
            if conceptCache.exists():
                with open(conceptCache, "r") as f:
                    data = json.load(f)
            else: 
                url = f'https://api.conceptnet.io/query?start=/c/en/{obj}&rel=/r/PartOf&limit={self.M}'
                data = requests.get(url).json()
                with open(conceptCache, "w") as f:
                    json.dump(data, f, indent=4)

            for edge in data.get('edges', []):
                if edge.get('start', {}).get('language', '') == 'en' and \
                            edge.get('end', {}).get('language', '') == 'en':
                    start = edge.get('start', {}).get('label', 'N/A').lower()
                    end = edge.get('end', {}).get('label', 'N/A').lower()
                    if start != end:
                        if end in objSet:
                            G.node(start, fillcolor='#F6E8E8', color='#C36F6F')
                            G.edge(start, end, label='PartOf')
                            if end in objSet:
                                majorObjSet.remove(obj) # remove minor objects
                            break
        
        # save visualization diagram
        save_path = str(output_dir / 'partof')
        self._save_gv(G, save_path)
        return majorObjSet

    # Extend the concept of each object (refer to ConceptNet)
    def _extend_obj_concept(self, obj_set):
        G_list = []
        for obj in obj_set:
            # search ConceptNet using 'RelatedTo' relationship
            conceptCache = Path(f'concept_cache\M{self.M}\RelatedTo\{obj}.json')
            conceptCache.parent.mkdir(parents=True,exist_ok=True)
            if conceptCache.exists():
                with open(conceptCache, "r") as f:
                    data = json.load(f)
            else: 
                url = f'https://api.conceptnet.io/query?start=/c/en/{obj}&rel=/r/RelatedTo&limit={self.M}'
                data = requests.get(url).json()
                with open(conceptCache, "w") as f:
                    json.dump(data, f, indent=4)

            G = nx.DiGraph()
            G.add_node(obj)
            for edge in data.get('edges', []):
                if edge.get('start', {}).get('language', '') == 'en' and \
                            edge.get('end', {}).get('language', '') == 'en':
                    start = edge.get('start', {}).get('label', 'N/A').lower()
                    end = edge.get('end', {}).get('label', 'N/A').lower()
                    weight = edge.get('weight', 0)
                    if start != end and weight >= 1.0:
                        G.add_edge(start, f"C-{end}", weight=weight, label='RelatedTo')       
            G.add_edge(obj, f"C-{obj}", weight=1.0, label='RelatedTo')
            G_list.append(G)

        # Merge all the concept subgraph of each object and form a extend graph
        extendedG = nx.compose_all(G_list)
        return extendedG

    # initialzation a empty graphviz's graph and set the graph style
    def _init_gv(self):
        G = graphviz.Graph('G', engine='neato', format='svg')
        G.attr(splines='true')
        G.attr(overlap='false')
        G.attr(nodesep='2.0', ranksep='2.0')
        G.attr(nodesep='1.5', ranksep='1.5', sep='+50')
        G.attr('node', shape='circle', style='filled', fillcolor='#E8F6F3',
                color='#6FC3B2', fontcolor='black', fontsize='10',
                fontname='Arial', margin='0.02')
        G.attr('edge', color='#F4A261', fontcolor='black', fontsize='8',
                fontname='Arial', labelfloat='false')
        return G

    # save the graphviz's graph
    def _save_gv(self, G, save_path):
        G.render(save_path, view=False)
        save_path = str(save_path).replace('#','_')
        save_path_svg = save_path + '.svg'
        save_path_png = save_path + '.png'
        cairosvg.svg2png(url=save_path_svg, write_to=save_path_png, dpi=300)
        os.remove(save_path_svg)
        os.remove(save_path)

    def _draw_nx_as_gv(self, G_nx, tabObjGroup, save_path):
        # init a empty graphviz's graph
        G = self._init_gv()

        # convert extend nx to gv
        for node in G_nx.nodes:
            G.node(str(node), fillcolor='#A8D0C9') if 'C-' in str(node) \
                                                   else G.node(str(node))
        for node1, node2, edge_info in G_nx.edges(data=True):
            label = str(edge_info['label'])
            weight = round(float(edge_info['weight']),2)
            G.edge(str(node1), str(node2), label=f'{label}, w={weight}')

        # Set the groups' color to red
        for group, members in tabObjGroup.items():
            G.node(group, fillcolor='#C94A4A', color='#C36F6F')
            for member in members:
                G.node(member, fillcolor='#F6E8E8', color='#C36F6F')

        # save graph
        self._save_gv(G, save_path)

    # convert group table to gv for visualization and save it
    def _grouptab2gv(self, tabObjGroup, save_path):
        G = self._init_gv()
        for group, members in tabObjGroup.items():
            G.node(group, fillcolor='#C94A4A', color='#C36F6F')
            for member in members:
                G.node(member, fillcolor='#F6E8E8', color='#C36F6F')
                G.edge(member, group)
        self._save_gv(G, save_path)

    # Create a corresponding table between group and object for reference
    def get_concept_table(self, obj_set, output_dir, summarized_tpls):

        # extend the concept for each object
        extend_G = self._extend_obj_concept(obj_set)
        concepts = [node for node in extend_G.nodes if 'C-' in node]
        objs = {node for node in extend_G.nodes if 'C-' not in node}

        # Get object coverage differentiated hub object
        objCoverage = self._get_obj_coverage(obj_set, summarized_tpls)

        # remove unimportant concept
        extend_G = self._remove_minor_concept(extend_G)

        # Create a corresponding table between group and object for reference
        tabGroupObj = {} # {member: group}
        tabObjGroup = {} # {group: [member, ...]}
        # initializa the save path
        extendG_save_path = str(output_dir / 'extend')
        group_save_path = str(output_dir / 'group')

        # start iteration! in each iteration, pick up the most important concept
        # and then, remove the concept and corresponding objects
        it = 0
        while len(concepts) != 0:
            # pick the most important concept and the related objects (member)
            bestConcept = max(concepts, key=lambda c: self._avg_weight(extend_G, c))
            members = list(extend_G.predecessors(bestConcept))

            numHubObjs = sum(objCoverage[m] >= self.tau for m in members)
            if numHubObjs > 1:
                extend_G.remove_node(bestConcept)
            else:
                # store the group into group table
                tabObjGroup[bestConcept] = members
                tabGroupObj.update({m: bestConcept for m in members})
                # remove the concept and the corresponding objects from extend_G
                extend_G = self._remove_group(extend_G, bestConcept)
                objs.difference_update(members)

            # remove unimportant concepts
            extend_G = self._remove_minor_concept(extend_G)
            concepts = [node for node in extend_G.nodes if 'C-' in node]

            # draw process
            it += 1
            if self.draw:
                extend_save_path_it = f'{extendG_save_path}_{it}'
                grouptab_save_path_it = f'{group_save_path}_{it}'
                self._draw_nx_as_gv(extend_G, {bestConcept:members}, extend_save_path_it)
                self._grouptab2gv(tabObjGroup, grouptab_save_path_it)

        # let isolated object form a group of its own
        for remain_node in objs:
            tabObjGroup['C-'+remain_node] = [remain_node]
            tabGroupObj[remain_node] = 'C-'+remain_node

        return tabGroupObj, tabObjGroup
    
    # remove the concept and the corresponding objects
    def _remove_group(self, G, concept):
        relatedObjs = list(G.predecessors(concept))
        relatedObjs.append(concept)
        G.remove_nodes_from(relatedObjs)
        return G

    # Remove unimportant concepts witch has no more than two associated objects
    def _remove_minor_concept(self, G):
        nodes_to_remove = [node for node in G.nodes \
                           if G.in_degree(node) <= 1 and "C-" in node]
        G.remove_nodes_from(nodes_to_remove)
        return G
        

    def _avg_weight(self, G:nx.DiGraph, node:str):
        weights = [data['weight'] for _, _, data in G.in_edges(node, data=True)]
        return sum(weights) / len(weights) if weights else 0
    
    def _get_obj_coverage(self, obj_set, summarized_tpls):
        objCoverRate = {obj: 0 for obj in obj_set}
        numTotalTpl = sum(len(rel_info["srcs"]) for rel_info in summarized_tpls.values())
        for (obj1, _, obj2), rel_info in summarized_tpls.items():
            numTpl = len(rel_info["srcs"])
            objCoverRate[obj1] += numTpl
            objCoverRate[obj2] += numTpl
        objCoverRate = {obj: numTpl/numTotalTpl for obj, numTpl in objCoverRate.items()}
        return objCoverRate

    def get_major_tpl(self, majorObjSet, summarized_tpls):
        majorTpls = {tplName:info for tplName, info in summarized_tpls.items() \
                     if ({tplName[0], tplName[2]} <= set(majorObjSet))}
        return majorTpls


        