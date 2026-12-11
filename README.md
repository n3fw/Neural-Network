# Neural-Network

Classification of sea animal images (8 classes: Dolphin, Fish, Octopus, Otter, Seal, Sharks, Squid, Whale) with CNNs built with Keras, then transfer learning with MobileNetV2.

## Project structure

```
Neural-Network/
├── data/                              images, one folder per class (4397 images before cleaning)
│   └── duplicates/                    copies of the duplicate images found by the notebook (rebuilt at each run, not a class)
├── src/
│   ├── model.py                       CNN class: configure, build, train and save a model
│   └── utils.py                       helper functions shared by the two notebooks (saving, scores, statistical tests, image preparation)
├── Notebook/
│   ├── sea_animals_classification.ipynb   main notebook: data, cleaning, Part 1 to Part 4, final test
│   └── experiments.ipynb                  extra checks: MobileNetV2 at 96x96, oversampling, SGD, learning curve,
│                                          bias / variance, leak check, McNemar tests, Grad-CAM, calibration
├── results/                           results of every model
│   ├── <model>_v<n>/                  one folder per model tried
│   │   ├── weights/                   model.keras (full model, reload with keras.models.load_model)
│   │   ├── train_loss.csv             loss / accuracy / learning rate per epoch on the training set
│   │   ├── valid_loss.csv             the same on the validation set
│   │   ├── valid_output.json          validation loss, accuracy, accuracy per class, confusion matrix (used for the choices)
│   │   ├── test_output.json           the same on the test set (models 1, 2 and 3, written only at the end)
│   │   └── config.yaml                parameters used for the training
│   ├── hp_search/                     grid search of Part 4: tl_trials.csv, phase 1 weights, tl_best.keras (final model)
│   └── split.json                     train / validation / test images, written by the main notebook, read by experiments.ipynb
├── Presentation/
│   ├── NeuralNetworks.pptx            slides of the project
│   └── NeuralNetworks.pdf             the same in PDF
└── requirements.txt
```

## How to run

```
pip install -r requirements.txt
```

1. Open `Notebook/sea_animals_classification.ipynb` from the `Notebook/` folder (the paths `../data`, `../src` and `../results` are relative to it) and run all the cells.
2. Then open `Notebook/experiments.ipynb` and run all the cells. It reuses the split and the models of the main notebook.

The notebooks find alone if they run on Google Colab or on a computer. On Colab, put the project folder on Google Drive and write its path in `PROJECT_DIR` (first code cell).

Every model is saved in `results/<model>_v1/`. If this folder exists, the model is loaded instead of trained again: with the full `results/`, both notebooks run in a few minutes, even on a CPU. Tested with Python 3.13.

## Method

- Cleaning: 80 exact duplicates (MD5: 55 images in two classes, 25 extra copies) and 36 near-duplicates (dHash: same photo resized or saved again) are removed, so 4281 images are used. No test image has a near copy in the training set.
- Exact copies are found with an MD5 fingerprint, near copies with a difference hash (dHash, 3 bits or less out of 64).
- Images are padded to a square with black borders (96x96 for the CNNs, 160x160 for MobileNetV2), so they keep their proportions.
- Split 70 / 15 / 15, stratified, `random_state = 42`: 2996 / 642 / 643 images.
- All the analysis, comparisons and the choice of the final model are made on the **validation set**. The **test set** is used only at the end, to report the final scores, with a 95% interval and McNemar tests.
- Metrics: accuracy (used to choose, the classes are only slightly unbalanced: ratio 1 : 1.86), macro F1 (every class counts the same), ROC-AUC and PR-AUC.

## Results

Main notebook:

| Model | Parameters | Validation accuracy | Test accuracy (95% interval) |
|---|---|---|---|
| Part 1: simple CNN (Flatten + Dense) | 2.45M | 55.5% | 55.5% (51.7 - 59.4) |
| Part 2: deeper CNN (BatchNorm, GlobalAveragePooling, callbacks) | 1.21M | 57.6% | 59.9% (56.1 - 63.7) |
| Part 3: MobileNetV2 pre-trained on ImageNet + fine-tuning (30 layers, lr 0.00001) | 2.27M | 80.7% | 82.0% (79.0 - 84.9) |
| Part 4: tuned MobileNetV2 (60 layers, lr 0.0001), **final model** | 2.27M | **83.8%** | **87.9% (85.3 - 90.4)** |

Extra checks (experiments.ipynb):

| Model | Validation accuracy | Test accuracy (95% interval) |
|---|---|---|
| MobileNetV2 with 96x96 images | 76.0% | 76.8% (73.6 - 80.1) |
| Part 2 + oversampling | 53.1% | 53.5% (49.6 - 57.4) |
| Part 2 + SGD with momentum | 55.8% | 59.1% (55.3 - 62.9) |

- Final model: tuned MobileNetV2, chosen on the validation set. On the test set: macro F1 87.7%, ROC-AUC 0.986, PR-AUC 0.939. Otter is the easiest class (F1 99%), Sharks and Whale the hardest (F1 80% and 82%). Its main confusion is Squid to Octopus (10 images).
- Grad-CAM shows that the final model looks at the animal, not at the black borders added by the padding.
- Pre-training brings most of the gain: +18.4 points at the same image size (96x96). Bigger images add 4.7 points.
- Oversampling makes model 2 worse, SGD gives the same result as Adam, and the learning curve goes up with more images: the CNN trained from scratch is limited by the amount of data.
- Limits: each model is trained once, with one seed; in the grid search, the runs with lr 0.00001 reached the 15-epoch limit, so they may be a little undertrained; the photos come from one web source; the test set is small (643 images).
