# Cancer-Fusion-AI-blog

Build log for [Cancer Fusion AI](https://github.com/Avnish1505/cancer-fusion-ai), a skin-lesion classifier trained on HAM10000.

**The model that failed away from home** covers why v1 lost seven points of balanced accuracy on the official ISIC 2018 test set, a decision-threshold fix that only moved errors around, and the v2 retrain that took external balanced accuracy from 0.653 to 0.782 and halved false alarms from the malignant flag.

Read it at **https://avnish1505.github.io/Cancer-Fusion-AI-blog/**

The whole post is one self-contained file, `index.html`: no build step and no dependencies apart from Google Fonts. Open it in a browser to read it locally. It has a light/dark toggle and an interactive sensitivity slider drawn from the model's real ISIC 2018 outputs.

Every number in the post can be recomputed from logits committed to the main repo:

```bash
git clone https://github.com/Avnish1505/cancer-fusion-ai.git
cd cancer-fusion-ai
python -m src.analyze_v2
```

Cancer Fusion AI is a research and learning project, not a medical device.
