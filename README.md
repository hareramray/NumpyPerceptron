# NumPy Perceptron on CSV Dataset

This project provides a simple, from-scratch Perceptron implemented in NumPy and a small CSV dataset generator for binary classification.

- Dataset columns: `x1,x2,label`
- Labels are integers `0` and `1`
- The perceptron trains on the CSV and reports accuracy and mistakes per epoch

## Project layout

- `scripts/generate_dataset.py` — generates `data/train.csv` and `data/test.csv`
- `src/perceptron.py` — Perceptron implementation in NumPy
- `src/train.py` — CLI to train/evaluate on CSVs
- `data/` — output folder for CSV datasets

## Quickstart (Windows PowerShell)

1) Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

2) Generate a dataset (creates `data/train.csv` and `data/test.csv`):

```powershell
python .\scripts\generate_dataset.py --out data --train 200 --test 100 --seed 42
```

3) Train the perceptron:

```powershell
python .\src\train.py --lr 0.1 --epochs 25 --out-model .\models\perceptron.npz
```

Optional args:

- `--train <path>` and `--test <path>` to point at CSVs
- `--lr <float>` learning rate (default 0.1)
- `--epochs <int>` number of epochs (default 25)
- `--seed <int>` RNG seed (default 42)
- `--no-shuffle` disable shuffling per epoch
- `--out-model <path>` save the trained model (e.g., `models/perceptron.npz`)
 - `--out-model <path>` save the trained model (e.g., `models/perceptron.npz`)
 - `--plot-dir <path>` save a PNG decision-boundary plot per epoch (2D features only)
 - `--plot-every <int>` save a plot every N epochs (default 1)

4) Run predictions with a saved model:

```powershell
python .\src\predict.py --model .\models\perceptron.npz --data .\data\test.csv --out .\data\test_with_preds.csv
```
This prints accuracy (if labels are present) and writes a CSV with an extra `pred` column.

### Visualize the decision boundary during training

Generate per-epoch plots (requires 2D features):

```powershell
python .\src\train.py --train .\data\train.csv --test .\data\test.csv --lr 0.1 --epochs 5 --plot-dir .\plots --plot-every 1
```

This writes PNGs like `epoch_000.png`, …, and `final.png` to the `plots/` folder, showing the data points and the current separating line.

Create an animated GIF from the per-epoch PNGs:

```powershell
python .\scripts\make_gif.py --in-dir .\plots --pattern epoch_*.png --out .\plots\training.gif --fps 2.5
```

This produces `plots\training.gif` that animates the boundary evolving over epochs. Adjust `--fps` to speed up or slow down the animation.

## Train with your own CSVs and save a model

Use your own CSV files in the same format (`x1,x2,label`) and point the trainer at them. The last column must be integer labels 0/1.

```powershell
python .\src\train.py --train .\data\train.csv --test .\data\test.csv --lr 0.1 --epochs 25 --out-model .\models\perceptron.npz
```

This will:

- Load features from all columns except the last and labels from the last column
- Train the perceptron for the specified epochs and learning rate
- Report accuracy on train/test (if provided)
- Save the trained model to `.\models\perceptron.npz`

Also save per-epoch plots while training (2D features only):

```powershell
python .\src\train.py --train .\data\train.csv --test .\data\test.csv --lr 0.1 --epochs 25 --out-model .\models\perceptron.npz --plot-dir .\plots --plot-every 1
```

This writes PNGs like `epoch_000.png`, …, and `final.png` to `.\plots`. You can optionally create an animated GIF from those frames using:

```powershell
python .\scripts\make_gif.py --in-dir .\plots --pattern epoch_*.png --out .\plots\training.gif --fps 2.5
```

Later, load the saved model and run predictions:

```powershell
python .\src\predict.py --model .\models\perceptron.npz --data .\data\test.csv --out .\data\test_with_preds.csv
```

Tip: If your CSV has only features (no label column), `predict.py` still works (it will skip accuracy and only output predictions).

## Human-meaningful dataset: exam pass prediction

This project also includes a human-meaningful dataset where:

- `x1` = hours studied per week (0..20)
- `x2` = attendance percentage (50..100)
- `label` = pass (1) / fail (0) based on a simple linear rule

Generate the dataset:

```powershell
python .\scripts\generate_exam_dataset.py --out data --train 300 --test 150 --seed 42 --noise 0.02
```

Train/evaluate on it:

```powershell
python .\src\train.py --train .\data\exam_train.csv --test .\data\exam_test.csv --lr 0.1 --epochs 50
```

Notes:

- Use `--noise 0.0` for a cleaner dataset, or increase noise for realism.
- Features have different scales (hours vs attendance), so standardizing can help other learners. The basic perceptron here works directly on the raw features.

## CSV format

Header row required: `x1,x2,label`

Example (two rows):

```
x1,x2,label
-1.234,0.567,0
2.001,1.982,1
```

## What the CSV data is for

The CSVs provide the supervised learning data for the perceptron:

- `x1,x2` are the two numeric features for each sample.
- `label` is the ground-truth class as an integer `0` or `1`.
- `data/train.csv` is used to fit the perceptron; `data/test.csv` is used to evaluate it on unseen data.

You can also bring your own CSVs in the same format and point the trainer to them with `--train` and `--test`.

## Notes

- The dataset generator makes two Gaussian blobs that are linearly separable by design (with some noise controlled by `--std`).
- The perceptron outputs 0/1 labels. Internally it uses {-1,+1} during updates.

## How training works (Perceptron) 🧠

At its core, the perceptron learns a linear decision boundary. Given features $x \in \mathbb{R}^d$, weights $w \in \mathbb{R}^d$, and bias $b \in \mathbb{R}$, it computes a score (activation):

$$ a = w^\top x + b $$

The prediction is a threshold on that score:

$$ \hat{y} = \begin{cases}
1 & \text{if } a \ge 0 \\
0 & \text{otherwise}
\end{cases} $$

During training, we map labels to $\{-1, +1\}$ internally. For each misclassified sample $(x_i, y_i)$ with $y_i \in \{-1,+1\}$, we update:

$$ w \leftarrow w + \eta \, y_i \, x_i, \quad b \leftarrow b + \eta \, y_i $$

where $\eta$ is the learning rate. This nudges the hyperplane so the misclassified point becomes more likely to be correct next time.

### Training loop (flow)

```mermaid
graph TD
	A[Start epoch]
	B[Shuffle indices]
	C[For each sample i]
	D[Compute a = w*x + b]
	E{a >= 0?}
	F[y_hat = +1]
	G[y_hat = -1]
	H{y_hat == y_i?}
	I[No update]
	J[Update: w += eta*y_i*x_i; b += eta*y_i]
	K{More samples?}
	L[Log mistakes for epoch]
	M{More epochs?}
	N[Trained model]

	A --> B --> C --> D --> E
	E -- Yes --> F --> H
	E -- No --> G --> H
	H -- Correct --> I --> K
	H -- Mistake --> J --> K
	K -- Yes --> C
	K -- No --> L --> M
	M -- Yes --> A
	M -- No --> N
```

### Practical details in this repo

- We store weights and bias together as `self.w_` where the last element is the bias.
- The decision function is `X @ self.w_[:-1] + self.w_[-1]`, broadcasting the bias across samples.
- The trainer shuffles samples each epoch by default for better convergence stability; disable via `--no-shuffle`.
- The per-epoch mistake counts are in `clf.errors_` to visualize learning progress.
