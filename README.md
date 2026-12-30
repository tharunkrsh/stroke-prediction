# Stroke prediction from patient records

**Result: the best model caught 35 of 45 strokes (78%) in patients it had never seen, with a ROC AUC of 0.83.**
The catch: it also raised a lot of false alarms. Of the 276 patients it flagged, 35 (13%) had had a stroke.

![Share of strokes caught by each model](images/recall.png)

| Model | Strokes caught | Flagged patients who had a stroke | Accuracy | ROC AUC |
|---|---|---|---|---|
| **Logistic regression** | **35 of 45 (78%)** | 13% | 72% | **0.83** |
| Decision tree | 8 of 45 (18%) | 18% | 92% | 0.57 |
| Random forest | 3 of 45 (7%) | 12% | 93% | 0.78 |
| Always say "no stroke" | 0 of 45 | n/a | 95% | 0.50 |

**Why the least accurate model wins:** only 5% of patients had a stroke, so saying "no stroke" every time is 95% accurate and useless. Missing a stroke is worse than a false alarm, so I chose on strokes caught.

## Data

[Brain Stroke Dataset on Kaggle](https://www.kaggle.com/datasets/jillanisofttech/brain-stroke-dataset): age, glucose, BMI, blood pressure, heart disease, smoking and lifestyle. I used a 4,482-patient version with 223 strokes, so the Kaggle file may give slightly different numbers.

## Run it

Download the CSV into `data/`, then:

```
pip install -r requirements.txt
python stroke.py data/your-file.csv
```

## How it works

1. Hold back 20% of patients for testing, keeping the same share of strokes.
2. Scale the numbers and encode the categories.
3. Balance the classes: oversample strokes for logistic regression, weight them for the trees. This only touches training data.
4. Compare the three models, and check them with 5-fold cross-validation on the training data. Logistic regression caught 79% there, close to the test result.

**One thing I found:** patients with "Unknown" smoking status looked low-risk (3.2% had a stroke). Many of them are children (0.4%). Among adults it was 5.1%, about average.

## Limits

- With only 45 strokes in the test set, the true catch rate could be anywhere from 64% to 87% (95% interval).
- I kept the default cut-off of 50%. Tuning it would be the next step to reduce false alarms.
- This is a learning project on public data, not a medical tool.
