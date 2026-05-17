# Part 1: Neural Network Analysis - Customer Churn Prediction

This folder contains the code and results for building and tuning a Feed-Forward Neural Network to predict customer churn.

## Project Overview
* **Problem Type:** Binary Classification (Predicting if a customer will churn: 1 or 0).
* **Dataset:** 1,600 customer records with 16 features.

## Data Preprocessing
To prepare the raw data for the neural network, the following steps were taken:
1. **Imputation:** Missing categorical values were filled with the mode, and missing numerical values were filled with the median.
2. **Encoding:** Categorical text columns were converted to numbers using `LabelEncoder`.
3. **Scaling:** Numerical features were standardized using `StandardScaler` to ensure the neural network processes weights evenly.
4. **Splitting:** The data was split into an 80% training set and a 20% testing set.

## Baseline Model Architecture
A standard feed-forward Sequential model was built:
* **Input/Hidden Layer 1:** 32 neurons, `relu` activation.
* **Hidden Layer 2:** 16 neurons, `relu` activation.
* **Output Layer:** 1 neuron, `sigmoid` activation (to output a probability between 0 and 1).
* **Compilation:** `adam` optimizer and `binary_crossentropy` loss.

## Results & Hyperparameter Tuning
The baseline model performed exceptionally well, achieving an accuracy of **~98.25%**. 

To explore optimization, three additional experiments were run and saved to `results/model_comparison_table.csv`:
1. **Wider Network:** Increased neurons to 64 and 32.
2. **Higher Learning Rate:** Increased Adam optimizer LR to 0.01.
3. **More Epochs & Larger Batch:** 100 epochs with a batch size of 64.

Because the baseline model was already achieving near-perfect accuracy on this specific dataset, the hyperparameter adjustments resulted in minor fluctuations rather than massive leaps in performance. The visual confusion matrix and classification report are saved in `results/evaluation_outputs.png`.