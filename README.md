# Scene-Specific Anomalous Relationship Detection Using Scene Graph Summarization
Yu-Chen Lai, Motoharu Sonogashira, Itthisak Phueaksri, Yasutomo Kawanishi; Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR) Workshops, 2025, pp. 3995-4003
[paper link](https://openaccess.thecvf.com/content/CVPR2025W/VAND/html/Lai_Scene-Specific_Anomalous_Relationship_Detection_Using_Scene_Graph_Summarization_CVPRW_2025_paper.html)

## Set environment variables
Create the configuration file `~/.bash_profile` (only first time) 
```linux
# pyenv paths
export PYENV_ROOT="$HOME/.pyenv" 
export PATH="$PYENV_ROOT/bin:$PATH"
export PATH="~/.local/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"

# pipenv property
export PIPENV_VENV_IN_PROJECT=1

# graphviz path
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/usr/local/graphviz/lib
export PATH="$HOME/usr/local/graphviz/bin:$PATH"
```

Load the configuration file
```linux
source ~/.bash_profile
```

## Set virtual environment
create virtual environment with python 3.9 (only first time)
```linux
pyenv virtualenv 3.9.0 sard
```

activate virtual environment
```linux
pyenv activate sard
```

install dependency packages (only first time)
p.s. pip version = 24.0
```linux
pip install -r requirements.txt
```

## Download SGG model's pretrained weight ([EGTR](https://github.com/naver-ai/egtr) and [RelTr](https://github.com/yrcong/RelTR) pretrained on Visual Genome)
This folder contains pretrained weights released by the author of egtr in August 2024. Please download and unzip it. [Download](https://drive.google.com/file/d/1A_413WsLSYd3rN6GXRqpwgUwIKp3OEhU/view?usp=drive_link)
Please place it under the SARD project. The file structure is as follows:

``` nginx
SARD/
├── egtr/
├── reltr/
└── pretrained_weight/ ← (this)
    ├── egtr/
    └── reltr/
```

## Prepare dataset
[Download SARD indoor dataset
](https://drive.google.com/file/d/1UEuMjpYOqxjKX1BQAZJ2v-tHMl234Reh/view?usp=drive_link)

The data structure is as follows:

```
SARD_IndoorDataset/
├── office/
|   ├── img/
|   |   ├── 0#1.png
|   |   ├── 0#2.png
|   |   ├── 0#3.png
|   |   ├── ...
|   |   ├── 1#61.png
|   |   ├── 1#62.png
|   |   ├── ...
|   |   └── 1#123.png
|   ├── imgset_config/
|   |   ├── imgset11_config.json
|   |   ├── imgset21_config.json
|   |   └── imgset31_config.json
|   └── ground_truth.txt
└── dining_room/
    ├── img/...
    ├── imgset_config/...
    └── ground_truth.txt
```
* The `img` directory contains all the images of that scene, where images named 0#{image id} are normal, and those named 1#{image id} are anomalous.
* The `imgset_config` directory contains several image set configuration with different `N`. Each image set configuration file, `imgset{N}_config.json`, records which `N` images make up each image set. Our data includes the image configurations used in our experiments. You can also set a different `N` when running [csard.py](https://github.com/marow17623/SARD/blob/main/csard.py), and the configuration will be randomly generated automatically.
## Generate scene graph for  each images
--scene_name: 'office' or 'dining_room'
```
python sgg_egtr.py --scene_name scene_name --dataset_dir dataset_dir_path
```

#### An example command to generate scene graph for office scene
```
python sgg_egtr.py --scene_name office --dataset_dir \data\SARD_IndoorDataset
```

#### An example command to generate scene graph using RelTr
```
python sgg_reltr.py --scene_name office --dataset_dir \data\SARD_IndoorDataset
```

## Use C-SARD to detect anomalous relationships for the given scene
----scene_name: 'office' or 'dining_room'
----backbone: 'egtr' or 'reltr'
----N: integer > 1, default 31
```
python csard.py --scene_name scene_name --backbone backbone_name --dataset_dir dataset_dir_path --N N --enhanced
```

#### An example command to run C-SARD
```
python csard.py --scene_name office --backbone egtr --dataset_dir \data\SARD_IndoorDataset --N 31
```

#### An example command to run Enhanced C-SARD
```
python csard.py --scene_name office --backbone egtr --dataset_dir \data\SARD_IndoorDataset --N 31 --enhanced
```

#### An example command to run Enhanced C-SARD and get the result of ablation study
```
python csard.py --scene_name office --backbone egtr --dataset_dir \data\SARD_IndoorDataset --N 31 --enhanced --ablation
```