# Neural-Network

Classification of sea animal images (8 classes: Dolphin, Fish, Octopus, Otter, Seal, Sharks, Squid, Whale) with CNNs built with Keras.

## Project structure

```
Neural-Network/
├── data/                      images, one folder per class (4397 images)
│   └── duplicates/            copies of the duplicate images, rebuilt by the notebook (not on git)
├── src/
│   └── model.py               CNN class (sequential and residual models)
├── notebooks/
│   └── sea_animals_cnn.ipynb  data analysis, cleaning, training and evaluation of all the models
├── results/
│   └── <model>_v<n>/          one folder per model tried
│       ├── weights/           model.keras (full model, reload with keras.models.load_model)
│       ├── train_loss.csv     loss / accuracy / learning rate per epoch on the training set
│       ├── valid_loss.csv     the same on the validation set
│       ├── test_output.json   test loss, test accuracy, accuracy per class, confusion matrix
│       └── config.yaml        parameters used for the training
└── test.ipynb                 first tests of the residual CNN (conv_model1.keras)
```

The train / validation / test split (70 / 15 / 15, stratified, `random_state = 42`) is done in the notebook, so `data/` keeps one folder per class.

## How to run

Open `notebooks/sea_animals_cnn.ipynb` and run all the cells (the notebook must run from the `notebooks/` folder, the paths are relative to it). Needs `keras` (TensorFlow backend), `numpy`, `pillow`, `matplotlib`, `scikit-learn`.

- 80 duplicate images are removed before the training (55 that are in two classes at the same time, 25 copies in the same class): 4317 images are used.
- Part 2 is loaded from `results/cnn_improved_v1/weights/model.keras` if the file exists, otherwise it is trained again.
- Each run saves the models in a new version folder (`_v2`, `_v3`...), nothing is overwritten.

## Results (test set, 648 images)

| Model | Parameters | Test accuracy |
|---|---|---|
| `cnn_simple` : simple CNN (Flatten + Dense) | 2.45M | 57.3% |
| `cnn_improved` : deeper CNN (BatchNorm, GlobalAveragePooling, callbacks) | 1.21M | 62.8% |
| `cnn_residual` : same CNN with residual connections | 1.25M | 65.9% |
| `transfer_mobilenetv2` : MobileNetV2 pre-trained on ImageNet + fine-tuning | 2.27M | **84.7%** |

The hardest pairs are Whale / Dolphin, Squid / Octopus and Sharks / Whale. Details in the notebook and in `results/`.
