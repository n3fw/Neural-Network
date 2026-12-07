# Neural-Network

Classification of sea animal images (8 classes: Dolphin, Fish, Octopus, Otter, Seal, Sharks, Squid, Whale) with CNNs built with Keras.

## Project structure

```
Neural-Network/
├── data/                      images, one folder per class (4397 images)
│   └── duplicates/            copies of the duplicate images found by the notebook (rebuilt at each run, not a class)
├── src/
│   └── model.py               CNN class (sequential and residual models)
├── notebook/
│   └── sea_animals_cnn(1).ipynb  data analysis, cleaning, training, model choice and final test
│   └── hyperparameter_search.ipynb choice of hyperparameter
├── results/
│   └── <model>_v<n>/          one folder per model tried
│       ├── weights/           model.keras (full model, reload with keras.models.load_model)
│       ├── train_loss.csv     loss / accuracy / learning rate per epoch on the training set
│       ├── valid_loss.csv     the same on the validation set
│       ├── valid_output.json  validation loss, accuracy, accuracy per class, confusion matrix (used for the choices)
│       ├── test_output.json   the same on the test set (written only at the end, for the final report)
│       └── config.yaml        parameters used for the training
├── Presentation/
│   └── NeuralNetworks.pptx    slides of the project
├── archive/
│   ├── test.ipynb             first tries of a residual CNN (no longer runs: model.py moved to src/)
│   └── conv_model1.keras
└── requirements.txt
```

The train / validation / test split (70 / 15 / 15, stratified, `random_state = 42`) is done in the notebook, so `data/` keeps one folder per class.

## How to run

```
pip install -r requirements.txt
```

Then open `notebooks/sea_animals_cnn.ipynb` and run all the cells (the notebook must run from the `notebooks/` folder, the paths are relative to it). Tested with Python 3.13.

- 80 duplicate images are removed before the training (55 that are in two classes at the same time, 25 copies in the same class): 4317 images are used. The duplicates are copied in `data/duplicates/` to look at them.
- Part 2 is loaded from `results/cnn_improved_v1/` if the folder exists, otherwise it is trained again.
- Each new training saves the model in a new version folder (`_v2`, `_v3`...), nothing is overwritten.

## Method

All the analysis, comparisons and the choice of the final model are made on the **validation set**. The **test set** is used only once, at the end of the notebook, to report the final scores.

## Results

| Model | Parameters | Validation accuracy | Test accuracy |
|---|---|---|---|
| `cnn_simple` : simple CNN (Flatten + Dense) | 2.45M | 54.9% | 57.3% |
| `cnn_improved` : deeper CNN (BatchNorm, GlobalAveragePooling, callbacks) | 1.21M | 62.4% | 62.8% |
| `cnn_residual` : same CNN with residual connections | 1.25M | 63.4% | 65.9% |
| `transfer_mobilenetv2` : MobileNetV2 pre-trained on ImageNet + fine-tuning | 2.27M | **85.8%** | **84.7%** |

Final model (chosen on the validation set): MobileNetV2. The hardest pairs are Whale / Dolphin, Squid / Octopus and Sharks / Whale. Details in the notebook and in `results/`.
