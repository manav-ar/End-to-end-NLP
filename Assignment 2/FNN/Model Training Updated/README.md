# Word Level Language Modelling

## Required Packages and Installation Guide

##### Dataset: Dataset is already included under ```data/wikitext-2``` folder 

##### Outputs: Outputs for all models are specified in ```All_Training_Models.ipnyb``` file 

Required Packages: 
```
torch
torchtext
torchvision
numpy
pandas
```

Command to run to install all packages: 

```
python3 pip install requirements.txt 
!python pip install {folderpath}/requirements.txt
```

Note: Apporpriate torch version needs to be downloaded depending on host GPU and CPU versions. [this page](https://pytorch.org/get-started/previous-versions/)

## Instructions
### Training of Models

#### Not Inclusive of Weight Tying 

##### Running on Local Machine
```bash
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer rmsprop
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer rmsprop
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer adam
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer adam
python3 main.py--cuda --lr 0.01  --epochs 1 --optimizer sgd
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer sgd
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer adamw
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer adamw
```

##### Running on Google Collab
```bash
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer rmsprop
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer rmsprop
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer adam
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer adam
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer sgd
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer sgd
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer adamw
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer adamw
```

#### Inclusive of Weight Tieing

##### Running on Local Machine
```bash
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer rmsprop --tied
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer rmsprop --tied
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer adam --tied
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer adam --tied
python3 main.py--cuda --lr 0.01  --epochs 1 --optimizer sgd --tied
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer sgd --tied
python3 main.py --cuda --lr 0.01  --epochs 1 --optimizer adamw --tied
python3 main.py --cuda --lr 0.01  --epochs 10 --optimizer adamw --tied
```

##### Running on Google Collab
```bash
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer rmsprop --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer rmsprop --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer adam --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer adam --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer sgd --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer sgd --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 1 --optimizer adamw --tied
!python3 "{folder-path}/main.py" --cuda --lr 0.01  --epochs 10 --optimizer adamw --tied
```
### Text Generation for saved models

##### Saved Models: All saved models .pt file can be downloaded in the folder specified in this link ```https://drive.google.com/drive/folders/1fF2HXb_iz__-xIeIO8H-pJK_Z4CHofLU?usp=sharing```  

##### Saved models folder: 
-- SGD 
    -- model-model-FFNN-epoch-10-tiedsgd.pt
    -- model-model-FFNN-epoch-10-not_tiedsgd.pt 
    -- model-model-FFNN-epoch-1-tiedsgd.pt
    -- model-model-FFNN-epoch-1-not_tiedsgd.pt
-- RmsProp
    -- model-model-FFNN-epoch-10-not_tiedrmsprop.pt
    -- model-model-FFNN-epoch-10-not_tiedrmsprop.pt 
    -- model-model-FFNN-epoch-1-tiedrmsprop.pt
    -- model-model-FFNN-epoch-1-not_tiedrmsprop.pt
-- AdamW
    -- model-model-FFNN-epoch-10-tiedadamw.pt
    -- model-model-FFNN-epoch-10-not_tiedadamw.pt 
    -- model-model-FFNN-epoch-1-tiedadamw.pt
    -- model-model-FFNN-epoch-1-not_tiedadamw.pt
-- Adam
    -- model-model-FFNN-epoch-10-tiedadam.pt
    -- model-model-FFNN-epoch-10-not_tiedadam.pt 
    -- model-model-FFNN-epoch-1-tiedadam.pt
    -- model-model-FFNN-epoch-1-not_tiedadam.pt

##### Generating Text for Local Machine
```bash
python generate.py --checkpoint model-model-FFNN-epoch-10-not_tiedadamw.pt --model FFNN --cuda
python generate.py --checkpoint model-model-FFNN-epoch-10-not_tiedadamw.pt --model FFNN --cuda
python generate.py --checkpoint model-model-FFNN-epoch-10-not_tiedadamw.pt --model FFNN --cuda
python generate.py --checkpoint model-model-FFNN-epoch-10-not_tiedadamw.pt --model FFNN --cuda
```

##### Generating Text for Google Collab
```bash
!python3 "{folder-path}/generate.py" --checkpoint "{folder-path}/model-model-FFNN-epoch-10-not_tiedadamw.pt" --model FFNN --cuda
!python3 "{folder-path}/generate.py" --checkpoint "{folder-path}/model-model-FFNN-epoch-10-not_tiedrmsprop.pt" --model FFNN --cuda
!python3 "{folder-path}/generate.py" --checkpoint "{folder-path}/model-model-FFNN-epoch-10-not_tiedsgd.pt" --model FFNN --cuda
!python3 "{folder-path}/generate.py" --checkpoint "{folder-path}/model-model-FFNN-epoch-10-not_tiedadam.pt" --model FFNN --cuda
```

