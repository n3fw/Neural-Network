"""
Helper functions shared by sea_animals_classification.ipynb and experiments.ipynb.
Saving and loading the results, scores and statistical tests, plots and image preparation.
"""
import os #file and folder paths
import csv #reads and writes the training history
import json #reads and writes the scores
import gc #garbage collector, frees memory between two trainings
import numpy as np #array computations
import matplotlib.pyplot as plt #plots
import keras #saved models
from PIL import Image, ImageOps #opens and resizes the images
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, roc_auc_score, average_precision_score #scores
from sklearn.preprocessing import label_binarize #one column per class, used by the pr-auc
from scipy.stats import binomtest #exact test used by the mcnemar comparison
import model #our CNN class

RESULTS_DIR = os.path.join("..", "results") #root folder of the results, seen from the Notebook/ folder
CLASS_NAMES = [] #names of the 8 classes, set by the notebook once the data folder is read (utils.CLASS_NAMES = class_names)


def prepare_image(path, size, mode = "pad"):
    """
    Opens an image, converts it to RGB and brings it to a square of the given size.
    Input: path (path of the image), size (side in pixels), mode ("pad", "crop" or "stretch")
    Output: array of shape (size, size, 3), values 0 to 255
    """
    img = Image.open(path).convert("RGB") #RGBA or other modes become 3 channels
    if mode == "pad": #keeps the whole image and its proportions
        img = ImageOps.pad(img, (size, size), color = (0, 0, 0)) #longest side resized, black borders on the other side
    elif mode == "crop": #keeps the proportions but cuts the borders
        img = ImageOps.fit(img, (size, size)) #crops the centre to a square, then resizes
    else: #"stretch": the proportions change
        img = img.resize((size, size)) #changes the proportions
    return np.array(img)


def dhash(path):
    """
    Computes the difference hash of an image, a fingerprint of what it looks like.
    Input: path (path of the image)
    Output: array of 8 bytes (64 bits)
    """
    img = Image.open(path).convert("L").resize((9, 8)) #grey levels, 9 columns and 8 rows
    px = np.array(img, dtype = np.int16) #pixel values
    bits = (px[:, 1:] > px[:, :-1]).flatten() #64 comparisons between each pixel and its right neighbour
    return np.packbits(bits) #64 bits stored in 8 bytes


def new_result_folder(name):
    """
    Creates a new result folder without overwriting an older one.
    Input: name (name of the model, for example cnn_simple)
    Output: path of the new folder results/<name>_v<n>, with a weights subfolder
    """
    version = 1 #starts at v1
    while os.path.exists(os.path.join(RESULTS_DIR, name + "_v" + str(version))): #while this version already exists
        version += 1 #tries the next one
    folder = os.path.join(RESULTS_DIR, name + "_v" + str(version)) #first free name
    os.makedirs(os.path.join(folder, "weights")) #creates the folder and its weights subfolder
    return folder #path of the new folder

def save_training(cnn, folder, history, config):
    """
    Saves a trained model, its history and its settings.
    Input: cnn (CNN object), folder (result folder), history (dictionary returned by fit_model, or None), config (dictionary of the settings)
    Output: nothing, writes model.keras, train_loss.csv, valid_loss.csv and config.yaml
    """
    cnn.save_model(os.path.join(folder, "weights", "model.keras")) #saves the architecture and the weights in one file

    if history is not None: #a model loaded from a file has no history
        train_keys = [k for k in history if not k.startswith("val_")] #loss, acc and learning_rate of the training set
        valid_keys = [k for k in history if k.startswith("val_")] #val_loss and val_acc
        for file, keys in [("train_loss.csv", train_keys), ("valid_loss.csv", valid_keys)]: #one csv file per set
            with open(os.path.join(folder, file), "w", newline = "") as f: #opens the csv file for writing
                writer = csv.writer(f) #writer that turns a list into a csv row
                writer.writerow(["epoch"] + keys) #header row
                for e in range(len(history["loss"])): #one row per epoch
                    writer.writerow([e + 1] + [float(history[k][e]) for k in keys]) #epochs counted from 1

    with open(os.path.join(folder, "config.yaml"), "w") as f: #settings used for this model
        for key, value in config.items(): #one line per setting
            f.write(key + ": " + str(value) + "\n") #written as key: value

    print("Model saved in", folder) #confirms where the model is

def save_output(folder, file_name, loss, acc, cm):
    """
    Saves the scores of one evaluation in a json file.
    Input: folder (result folder), file_name (valid_output.json or test_output.json), loss, acc, cm (confusion matrix)
    Output: nothing, writes the json file
    """
    prefix = "test" if file_name.startswith("test") else "val" #key names depend on the evaluated set
    output = { #everything we want to keep about this evaluation
        prefix + "_loss": float(loss), #loss
        prefix + "_acc": float(acc), #accuracy
        "acc_per_class": {CLASS_NAMES[i]: float(cm[i, i] / cm[i].sum()) for i in range(len(CLASS_NAMES))}, #diagonal divided by the row sum, for each class
        "class_names": CLASS_NAMES, #names of the 8 classes
        "confusion_matrix": cm.tolist() #numpy array turned into a list for json
    }
    with open(os.path.join(folder, file_name), "w") as f: #opens the json file for writing
        json.dump(output, f, indent = 2) #readable json
    print("Saved", os.path.join(folder, file_name)) #confirms where the scores are

def load_trained(name):
    """
    Reloads a model saved in results/<name>_v1.
    Input: name (name of the model, for example cnn_improved)
    Output: keras model and its history (None if no history was saved)
    """
    folder = os.path.join(RESULTS_DIR, name + "_v1") #always reloads v1
    cnn_model = keras.models.load_model(os.path.join(folder, "weights", "model.keras")) #full keras model
    history = None #stays none if no history was saved
    if os.path.exists(os.path.join(folder, "train_loss.csv")): #the history only exists if it was saved
        history = {} #metric name, list of values per epoch
        for file in ["train_loss.csv", "valid_loss.csv"]: #train file then validation file
            with open(os.path.join(folder, file)) as f: #opens the csv file
                rows = list(csv.DictReader(f)) #each row becomes a dictionary
            for key in rows[0]: #column names
                if key != "epoch": #the epoch column is not a metric
                    history[key] = [float(row[key]) for row in rows] #rebuilds the list of values per epoch
    print("Model loaded from", folder) #confirms where the model comes from
    return cnn_model, history #model and history (or None)

def saved(name):
    """
    Checks if a model was already trained and saved.
    Input: name (name of the model, for example cnn_simple)
    Output: True if results/<name>_v1/weights/model.keras exists
    """
    return os.path.exists(os.path.join(RESULTS_DIR, name + "_v1", "weights", "model.keras")) #same path as save_training and load_trained

def check_same_split(name, acc, loaded):
    """
    Checks that a loaded model gives the same validation score as when it was saved, which means the images and the split are the same.
    Input: name (name of the model, for example cnn_simple), acc (validation accuracy measured now), loaded (True if the model was loaded)
    Output: nothing, the result is printed (a warning if the scores differ)
    """
    old_file = os.path.join(RESULTS_DIR, name + "_v1", "valid_output.json") #validation score saved with the model
    if not loaded or not os.path.exists(old_file): #only for a loaded model with a saved score
        return
    with open(old_file) as f:
        old_acc = json.load(f)["val_acc"] #validation accuracy saved with the model
    same = abs(old_acc - acc) < 0.002 #same score, so same validation images
    print("Saved validation accuracy:", round(old_acc, 4), "- now:", round(acc, 4), "- same images and same split:", same)
    if not same: #the loaded model would be measured on images it may have seen during training
        print("WARNING: the split is different from the one of the saved models. Stop and train them again (move the results folder).")


def evaluate(cnn, images, labels, title):
    """
    Measures a model on a set of images.
    Input: cnn (CNN object), images (array), labels (array of integers), title (text printed with the scores)
    Output: loss, accuracy and confusion matrix (8 x 8 array)
    """
    loss, acc = cnn.model.evaluate(images, labels, verbose = 0) #loss and accuracy on the given set
    predicted = np.argmax(cnn.predict_model(images), axis = 1) #class with the highest probability for each image
    cm = confusion_matrix(labels, predicted) #rows = true class, columns = predicted class
    print(title, "- accuracy:", round(acc, 4), "- loss:", round(loss, 4)) #prints the two scores
    return loss, acc, cm #scores and confusion matrix

def show_cm(cm, title):
    """
    Draws a confusion matrix.
    Input: cm (8 x 8 array), title (text)
    Output: nothing, the plot is displayed
    """
    ConfusionMatrixDisplay(cm, display_labels = CLASS_NAMES).plot(xticks_rotation = 45) #draws the matrix with the class names, x labels tilted
    plt.title(title) #title of the plot
    plt.show() #displays the plot

def top_mistakes(cm, n = 6):
    """
    Prints the most frequent confusions of a model.
    Input: cm (8 x 8 array), n (number of confusions to print, 6 by default)
    Output: nothing, the list is printed
    """
    mistakes = [] #list of (number of images, true class, predicted class)
    for i in range(len(CLASS_NAMES)): #true class
        for j in range(len(CLASS_NAMES)): #predicted class
            if i != j and cm[i, j] > 0: #outside the diagonal = mistake
                mistakes.append((cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j])) #stores the mistake
    mistakes.sort(reverse = True) #most frequent first
    print("Main mistakes (real -> predicted):") #header of the list
    for count, real, predicted in mistakes[:n]: #only the n most frequent
        print("  ", real, "->", predicted, ":", count, "images") #one line per mistake

def scores(cnn, images, labels):
    """
    Computes the main scores of a model on a set of images.
    Input: cnn (CNN object), images (array), labels (array of integers)
    Output: dictionary with acc, f1 (macro), roc_auc (macro, one class against the others), pr_auc (macro), pred (predicted classes) and probs (probabilities)
    """
    probs = cnn.predict_model(images) #probability of each class for each image
    probs = probs / probs.sum(axis = 1, keepdims = True) #exact sum of 1, needed by roc_auc_score
    pred = np.argmax(probs, axis = 1) #class with the highest probability
    onehot = label_binarize(labels, classes = range(len(CLASS_NAMES))) #one column per class, 1 for the true class
    return {
        "acc": float(np.mean(pred == labels)), #share of correct answers
        "f1": float(f1_score(labels, pred, average = "macro")), #f1 of each class, then the plain mean
        "roc_auc": float(roc_auc_score(labels, probs, multi_class = "ovr", average = "macro")), #each class against the others, then the mean
        "pr_auc": float(average_precision_score(onehot, probs, average = "macro")), #area under the precision-recall curve of each class, then the mean
        "pred": pred, #predicted classes
        "probs": probs #probabilities
    }

def interval(acc, n):
    """
    Computes the 95% interval of an accuracy.
    Input: acc (accuracy between 0 and 1), n (number of images)
    Output: lower and upper bounds, between 0 and 1
    """
    margin = 1.96 * np.sqrt(acc * (1 - acc) / n) #normal approximation of a proportion
    return acc - margin, acc + margin

def mcnemar(pred_a, pred_b, labels):
    """
    McNemar test between two models evaluated on the same images.
    Input: pred_a and pred_b (predicted classes of the two models), labels (true classes)
    Output: b (only a right), c (only b right), p-value (exact binomial test)
    """
    right_a = pred_a == labels #true where model a is right
    right_b = pred_b == labels #true where model b is right
    b = int(np.sum(right_a & ~right_b)) #images only model a gets right
    c = int(np.sum(~right_a & right_b)) #images only model b gets right
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0 #if the models were equal, b and c would be like heads and tails
    return b, c, p

def copy_layers(layer_list):
    """
    Builds new layers with the same settings as a list of layers.
    Input: layer_list (list of keras layers)
    Output: new list of keras layers, with new random weights
    """
    return [layer.__class__.from_config(layer.get_config()) for layer in layer_list] #same class and same settings, new object

def load_or_train(name, train_fn, config):
    """
    Loads a saved model, or trains and saves it if it does not exist yet.
    Input: name (name of the model folder), train_fn (function without input that returns a trained CNN object and its history), config (dictionary of settings written in config.yaml)
    Output: CNN object, history and result folder
    """
    if saved(name): #already trained and saved
        cnn = model.CNN() #empty cnn object
        cnn.model, history = load_trained(name) #saved model and history
        return cnn, history, os.path.join(RESULTS_DIR, name + "_v1")
    cnn, history = train_fn() #new training
    folder = new_result_folder(name) #results/<name>_v1
    save_training(cnn, folder, history, config) #saves the model, its history and its settings
    return cnn, history, folder

def plot_history(history, title):
    """
    Draws the loss and accuracy curves of a training, with a red line at the best epoch.
    Input: history (dictionary returned by fit_model), title (text)
    Output: nothing, two plots are displayed
    """
    best = int(np.argmin(history["val_loss"])) #best epoch = lowest validation loss
    for metric, name in [("loss", "Loss"), ("acc", "Accuracy")]: #one plot for the loss, one for the accuracy
        plt.plot(history[metric], label = "Training " + name)
        plt.plot(history["val_" + metric], label = "Validation " + name)
        plt.axvline(best, color = "red", linestyle = "--", label = "Best epoch") #red dashed line at the best epoch
        plt.xlabel("Epoch")
        plt.ylabel(name)
        plt.title(name + " per Epoch (" + title + ")")
        plt.legend()
        plt.show()

def free_memory():
    """
    Clears the previous models from memory before a new training.
    Input: nothing
    Output: nothing
    """
    keras.backend.clear_session() #forgets the previous models, avoids filling the gpu memory
    gc.collect() #frees the memory of the deleted objects
