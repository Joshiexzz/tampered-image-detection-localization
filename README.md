# Tampered image detection and localization

Our Minor Project. Give it an image and it answers two questions: **was this image edited, and how?** and **which part was edited?**

![An edited photo, the predicted mask and the class scores](inference_results/COCO_DF_C110B00000_00658409_result.png)

*An example that is half right. The mask finds the pasted piece, but the class is wrong: the file name says copy move and the model says enhancement.*

## Team

This is group work by four students:

* Abhinav Joshi
* Pranisha Shrestha
* Prashamshya Banepali
* Subidha Manandhar

Forked from [prashambanepali/Deep-Learning-Based-Tampered-Image-Detection-and-Localization](https://github.com/prashambanepali/Deep-Learning-Based-Tampered-Image-Detection-and-Localization), where the original commit was made.

## How it works

```mermaid
flowchart LR
    I[Image] --> R[Colour, 3 channels]
    I --> E[ELA, 3 channels]
    I --> N[Noise, 3 channels]
    R --> X[9 channels]
    E --> X
    N --> X
    X --> C[ResNet-50 classifier]
    C --> K[Class: authentic, copy move, enhancement, removal or splicing]
    X --> S[SegFormer-B2 localizer]
    K --> S
    S --> M[Mask of the edited area]
```

1. **Extra channels.** ELA (error level analysis) saves the image as JPEG again at quality 70, 80 and 90 and measures how much each spot changes. The noise channels are one Gaussian and two SRM filters that keep only the fine noise. Both can show edits that the eye misses.
2. **Classifier.** A ResNet-50 that takes the 9 channels and picks one of five classes.
3. **Localizer.** A SegFormer-B2 encoder with our own decoder. It gets the 9 channels and the class, and marks the edited pixels.

## Results

Both models were tested on images kept out of training. The classifier's split is 60,000 training, 7,500 validation and 7,500 test images, with the same number for each class.

**Classifier** (`best_classifier.pth`, epoch 58)

| Test | Accuracy |
| --- | --- |
| Average of four flipped copies of each image | **96.31%** |
| One look at each image | 95.93% |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| authentic | 1.0000 | 0.9967 | 0.9983 |
| copymove | 0.9522 | 0.9173 | 0.9345 |
| enhancement | 0.9170 | 0.9353 | 0.9261 |
| removal | 0.9973 | 0.9967 | 0.9970 |
| splicing | 0.9497 | 0.9693 | 0.9594 |

![Confusion matrix on the test set](eval_classifier/confusion_matrix.png)

**Localizer** (`best_localizer.pth`, epoch 9), measured over all test pixels

| Class | F1 | IoU |
| --- | --- | --- |
| copymove | 0.9012 | 0.8202 |
| enhancement | 0.8288 | 0.7076 |
| removal | 0.9535 | 0.9112 |
| splicing | 0.8530 | 0.7437 |
| **Overall** | **0.8786** | **0.7836** |

As a baseline, using the classifier's own Grad-CAM heatmap as a mask gives F1 0.2543 and IoU 0.1457 on the edited test images. A model trained on masks is clearly better at finding the edited area.

## Known limits

* **The localizer was told the right class during the test.** `test_evaluate.py` gives it the true class, but `infer.py` has only the classifier's guess. So the results on a new image can be lower than the table. We haven't measured by how much.
* **The model may partly learn how a file was saved.** Our earlier [single classifier](https://github.com/prashambanepali/Tampered_Image-ResNet-95.92-) calls untouched photos edited when they are cut to 256 x 256 and saved as JPEG quality 75. That hasn't been tested on this model, but the near perfect score for `authentic` is a reason to check.
* **The split can't be checked from this repository.** It was made at random, and the lists of files aren't published. If two edits of the same photo fell into training and test, the scores are a bit too high.
* **Don't compare 96.31% directly with the 95.92% of the single classifier.** That one is a validation score, and the settings are different. We also can't show that both used the same test images.
* `train_accuracy` in `logs/localizer_history.json` goes above 1 because of a counting error during training. It is fixed in the code now. The validation and test scores use far fewer pixels, so they aren't affected.

## Run it

You need Python 3.10 or newer.

**The trained weights aren't in this repository.** Get `best_classifier.pth` and `best_localizer.pth` from the team and put both in a folder named `checkpoints`. Then:

```
pip install -r requirements.txt
python infer.py --image path/to/image.jpg
```

The result is saved in `inference_results`. The first run downloads the SegFormer base model, so it needs internet. For an NVIDIA card, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) first. `infer.py` also works without one.

## Train it again

Put the images in `raw/<class>/images` and the masks in `raw/<class>/masks`. The mask of `photo.jpg` is `photo_GT.png`. Authentic images need no masks. The class folders are `authentic`, `copymove`, `enhancement`, `removal` and `splicing`.

| Step | Command |
| --- | --- |
| 1. Make the ELA and noise maps | `python precompute_maps.py` |
| 2. Split into training, validation and test | `python split_dataset.py` |
| 3. Train the classifier | `python train_classifier.py` |
| 4. Train the localizer | `python train_localizer.py` |
| 5. Test the classifier | `python evaluate_classifier.py` |
| 6. Test the localizer | `python test_evaluate.py` |
| 7. Test the Grad-CAM baseline | `python gradcam_table_metrics.py` |

Steps 3 and 4 need an NVIDIA card. The early stopping and `LOC_BATCH_SIZE` settings in `config.py` aren't used by the training code. The batch size is `BATCH_SIZE` in `config2.py`.

## Where the images come from

The images aren't in this repository, and the files don't record the full list of sources. The names of the example results (`COCO_DF_...`) match [DF2023](https://zenodo.org/record/7326540) by David Fischinger and Martin Boyer, CC BY 4.0, which is made from MS COCO photos. The team took authentic images from [MS COCO](https://cocodataset.org/#termsofuse), and collected other images from the internet with no fixed source. The licence of those is unknown, and the COCO and DF2023 terms don't cover them.

COCO's annotations are under CC BY 4.0. The COCO Consortium doesn't own the photos. They come from Flickr, and using them must follow the Flickr terms of use.

## Changes in this fork

The networks, settings and reported results are unchanged. These changes were made with help from Claude, an AI assistant:

* `logs/test_summary_dashboard.png` showed the EER bars under the wrong class names. `test_evaluate.py` is fixed, and the picture was drawn again from the same saved numbers.
* `evaluate.py` no longer miscounts pixels on very large sets on Windows.
* Added `requirements.txt` and this README.
