# Cancer-Fusion-AI-blog

Build log for [Cancer Fusion AI](https://github.com/Avnish1505/cancer-fusion-ai), a skin-lesion classifier trained on HAM10000.

**The model that failed away from home** covers why v1 lost seven points of balanced accuracy on the official ISIC 2018 test set, a decision-threshold fix that only moved errors around, and the v2 retrain that took external balanced accuracy from 0.653 to 0.782 and halved false alarms from the malignant flag.

Read it at **https://avnish1505.github.io/Cancer-Fusion-AI-blog/**

## The page

The page is drawn as a surface of skin with 1,511 moles on it, one for each image in the ISIC 2018 test set. They regroup into the figures as you scroll. Hold the dermatoscope over one and it shows the true class and what v1 and v2 predicted for that image. The lesions are drawn in code from the usual dermoscopic look of each class. They are not patient images.

- The sensitivity ruler re-cuts the malignant flag on the real scores.
- The skin tone slider recolours the whole page along the Monk Skin Tone Scale. It opens on a light or a deep tone to match the reader's system theme.
- Figures work with touch and with the arrow keys. Without WebGL the lesions become flat dots, and without JavaScript the full text is still there.

Everything is in `index.html`: no build step, no dependencies, nothing loaded from other sites. The fonts and the data are at the bottom of the file.

## Where the numbers come from

Every number in the post can be recomputed from logits committed to the main repo:

```bash
git clone https://github.com/Avnish1505/cancer-fusion-ai.git
cd cancer-fusion-ai
python -m src.analyze_v2
```

`tools/export_lesions.py` packs the same logits into the per-image table the page draws. It needs only NumPy and prints the headline metrics to stderr as a check:

```bash
python tools/export_lesions.py ../cancer-fusion-ai > lesions.json
```

Fonts: Commissioner and Shantell Sans, both under the SIL Open Font License. Skin tones: Monk Skin Tone Scale by Ellis Monk, CC BY 4.0.

Cancer Fusion AI is a research and learning project, not a medical device.
