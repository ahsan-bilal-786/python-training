"""
Module 03b Exercises: fast.ai Lite
==================================

6 exercises covering DataBlocks, training, evaluation, and export:
  - Create a DataBlock with different item/block types (1)
  - Train a model and evaluate with confusion matrix (2)
  - Experiment with learning rates (3)
  - Apply data augmentation and compare results (4)
  - Export a model and make predictions on new data (5)
  - Compare fast.ai model vs sklearn model on tabular data (6)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance (some exercises must be run in Jupyter)

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercises 1-3 run here; exercises 4-6 print guidance for Jupyter

Tips:
  - fast.ai always follows: DataLoaders → Learner → fit/fine_tune
  - If stuck, revisit the relevant notebook section
  - Exercises marked [JUPYTER] need a running Jupyter kernel with GPU support
"""

import numpy as np
import pandas as pd


# ============================================================================
# Exercise 1: Create a DataBlock for Image Classification
# ============================================================================

def create_image_datablock():
    """
    Create a DataBlock and DataLoaders for the Oxford-IIIT Pets dataset.

    This teaches you how fast.ai's DataBlock API works — it's the
    flexible way to configure any data pipeline.

    Steps:
      1. Import: from fastai.vision.all import *
      2. Download data: path = untar_data(URLs.PETS) / 'images'
      3. Create a DataBlock with:
         - blocks=(ImageBlock, CategoryBlock)  — input is image, output is category
         - get_items=get_image_files            — how to find the files
         - splitter=RandomSplitter(valid_pct=0.2, seed=42)
         - get_y=lambda x: x[0].isupper()      — label from filename
         - item_tfms=Resize(224)                — resize to 224x224
      4. Create DataLoaders: dls = dblock.dataloaders(path, bs=64)
      5. Return (dblock, dls)

    JS equivalent behavior:
      Think of DataBlock as a schema definition:
      const schema = {
        input: 'image',
        output: 'category',
        getItems: fs.readdirSync,
        getLabel: filename => filename[0] === filename[0].toUpperCase(),
      };

    Returns:
      (datablock, dataloaders) — the DataBlock object and its DataLoaders

    Hints:
      - DataBlock() takes blocks, get_items, splitter, get_y, item_tfms
      - dblock.dataloaders(path) creates the actual DataLoaders

    [JUPYTER] This exercise requires fast.ai. Run in a Jupyter notebook.
    """
    pass


# ============================================================================
# Exercise 2: Train a Model and Evaluate with Confusion Matrix
# ============================================================================

def train_and_evaluate():
    """
    Train a pet classifier and generate a confusion matrix.

    Steps:
      1. Use the DataLoaders from Exercise 1 (or create new ones)
      2. Create a vision_learner with resnet34 and metrics=error_rate
      3. Fine-tune for 2 epochs: learn.fine_tune(2)
      4. Create a ClassificationInterpretation:
         interp = ClassificationInterpretation.from_learner(learn)
      5. Get the confusion matrix data: interp.confusion_matrix()
      6. Return a dict with:
         - 'error_rate': the final validation error rate (float)
         - 'confusion_matrix': the confusion matrix (numpy array)
         - 'most_confused': interp.most_confused(min_val=2) (list of tuples)

    JS equivalent behavior:
      const results = {
        errorRate: 1 - accuracy,
        confusionMatrix: [[tp, fp], [fn, tn]],
        mostConfused: [['Siamese', 'Birman', 5], ...]
      };

    Returns:
      dict with keys 'error_rate', 'confusion_matrix', 'most_confused'

    Hints:
      - learn.recorder.values[-1] gives the last epoch's metrics
      - ClassificationInterpretation.from_learner(learn) for analysis

    [JUPYTER] This exercise requires fast.ai with GPU. Run in a Jupyter notebook.
    """
    pass


# ============================================================================
# Exercise 3: Experiment with Learning Rates
# ============================================================================

def learning_rate_experiment():
    """
    Compare model performance with different learning rates.

    Steps:
      1. Create DataLoaders (same as Exercise 1 or use MNIST for speed)
      2. For each learning rate in [1e-1, 1e-2, 1e-3, 1e-4]:
         a. Create a fresh vision_learner (resnet18 for speed)
         b. Train for 2 epochs with fit_one_cycle(2, lr)
         c. Record the final validation loss
      3. Also run learn.lr_find() on a fresh learner and record the
         suggested learning rate (lr_result.valley)
      4. Return a dict:
         {
           'results': {lr_value: final_valid_loss, ...},
           'suggested_lr': the lr_find() suggestion
         }

    This exercise demonstrates:
      - Too-high LR causes loss to explode
      - Too-low LR causes very slow learning
      - lr_find() picks a good middle ground

    Returns:
      dict with 'results' (dict of lr→loss) and 'suggested_lr' (float)

    Hints:
      - Use resnet18 instead of resnet34 for faster training
      - learn.recorder.values[-1][0] gives the final validation loss
      - lr_find().valley gives the suggested learning rate

    [JUPYTER] This exercise requires fast.ai with GPU. Run in a Jupyter notebook.
    """
    pass


# ============================================================================
# Exercise 4: Apply Data Augmentation and Compare Results
# ============================================================================

def augmentation_comparison():
    """
    Train two models — one with and one without data augmentation — and compare.

    Steps:
      1. Create DataLoaders WITHOUT augmentation:
         dls_no_aug = ImageDataLoaders.from_name_func(
           path, get_image_files(path), valid_pct=0.2, seed=42,
           label_func=lambda x: x[0].isupper(),
           item_tfms=Resize(224)
         )
      2. Create DataLoaders WITH augmentation:
         dls_aug = ImageDataLoaders.from_name_func(
           path, get_image_files(path), valid_pct=0.2, seed=42,
           label_func=lambda x: x[0].isupper(),
           item_tfms=Resize(460),
           batch_tfms=aug_transforms(size=224, mult=2.0)
         )
      3. Train both with resnet34, fine_tune(3)
      4. Return a dict:
         {
           'no_aug_error': error rate without augmentation,
           'aug_error': error rate with augmentation,
           'improvement': no_aug_error - aug_error
         }

    Returns:
      dict with error rates and improvement

    Hints:
      - aug_transforms() provides sensible default augmentations
      - The augmented model should perform better (lower error)
      - item_tfms=Resize(460) + batch_tfms size=224 enables RandomResizedCrop

    [JUPYTER] This exercise requires fast.ai with GPU. Run in a Jupyter notebook.
    """
    pass


# ============================================================================
# Exercise 5: Export a Model and Make Predictions on New Data
# ============================================================================

def export_and_predict():
    """
    Train a model, export it, load it back, and make predictions.

    Steps:
      1. Create DataLoaders and train a model (reuse from Exercise 2 or start fresh)
      2. Export: learn.export('exercise_model.pkl')
      3. Load it back: loaded = load_learner('exercise_model.pkl')
      4. Get 10 validation image paths
      5. For each image, call loaded.predict(img_path) to get:
         - predicted class
         - prediction index
         - probability tensor
      6. Return a list of dicts:
         [{'path': str, 'prediction': str, 'confidence': float}, ...]

    JS equivalent behavior:
      const predictions = images.map(img => ({
        path: img.path,
        prediction: model.predict(img),
        confidence: model.confidence(img),
      }));

    Returns:
      list of 10 dicts, each with 'path', 'prediction', 'confidence'

    Hints:
      - learn.export(filename) saves the model
      - load_learner(filename) loads it back
      - pred_class, pred_idx, probs = loaded.predict(img_path)
      - confidence = probs[pred_idx].item()

    [JUPYTER] This exercise requires fast.ai. Run in a Jupyter notebook.
    """
    pass


# ============================================================================
# Exercise 6: Compare fast.ai Model vs sklearn on Tabular Data
# ============================================================================

def fastai_vs_sklearn():
    """
    Train the same tabular dataset with both fast.ai and sklearn,
    then compare their performance.

    This exercise bridges Module 03 (sklearn) and Module 03b (fast.ai).

    Steps:
      1. Load the Adult Income dataset:
         path = untar_data(URLs.ADULT_SAMPLE)
         df = pd.read_csv(path/'adult.csv')
      2. Define features and target:
         - cat_features: ['workclass', 'education', 'marital-status',
                          'occupation', 'relationship', 'race']
         - cont_features: ['age', 'fnlwgt', 'education-num']
         - target: 'salary'
      3. Train a fast.ai tabular model:
         - TabularDataLoaders.from_df(df, ...)
         - tabular_learner(dls, metrics=accuracy)
         - learn.fit_one_cycle(3)
         - Get validation accuracy
      4. Train an sklearn model on the same data:
         - Use LabelEncoder + pd.get_dummies for categorical features
         - Split 80/20 with random_state=42
         - RandomForestClassifier(n_estimators=100, random_state=42)
         - Get test accuracy
      5. Return:
         {
           'fastai_accuracy': float,
           'sklearn_accuracy': float,
           'winner': 'fastai' or 'sklearn'
         }

    Returns:
      dict comparing both models

    Hints:
      - fast.ai handles categorical encoding automatically
      - For sklearn you need to encode categoricals manually
      - Both should get ~82-85% accuracy on this dataset

    [JUPYTER] The fast.ai portion requires Jupyter. The sklearn portion
    can run anywhere. Try implementing both to compare.
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run all exercise checks and report results."""
    total = 6
    jupyter_exercises = {1, 2, 3, 4, 5, 6}

    print("\n" + "=" * 60)
    print("  Module 03b Exercise Results")
    print("=" * 60 + "\n")

    # Check if fast.ai is available
    fastai_available = False
    try:
        import fastai
        fastai_available = True
        print(f"  fast.ai {fastai.__version__} detected\n")
    except ImportError:
        print("  fast.ai not installed — install with: pip install fastai")
        print("  Most exercises require Jupyter + fast.ai.\n")

    results = []

    def check(num, description, condition):
        status = "PASS" if condition else "FAIL"
        results.append((num, description, status))
        icon = "✅" if condition else "❌"
        print(f"  {icon} Exercise {num}: {description} — {status}")

    def skip(num, description):
        results.append((num, description, "SKIP"))
        print(f"  ⏭️  Exercise {num}: {description} — SKIP (run in Jupyter)")

    # --- Exercise 1: DataBlock ---
    try:
        result = create_image_datablock()
        if result is None:
            skip(1, "Create image DataBlock")
        else:
            dblock, dls = result
            check(1, "Create image DataBlock",
                  dls is not None and hasattr(dls, 'train') and hasattr(dls, 'valid'))
    except Exception as e:
        if "fastai" in str(type(e).__module__).lower() or not fastai_available:
            skip(1, "Create image DataBlock")
        else:
            check(1, f"Create image DataBlock (Error: {e})", False)

    # --- Exercise 2: Train and Evaluate ---
    try:
        result = train_and_evaluate()
        if result is None:
            skip(2, "Train and evaluate with confusion matrix")
        else:
            check(2, "Train and evaluate with confusion matrix",
                  'error_rate' in result
                  and 'confusion_matrix' in result
                  and 'most_confused' in result
                  and 0 < result['error_rate'] < 0.5)
    except Exception as e:
        if not fastai_available:
            skip(2, "Train and evaluate with confusion matrix")
        else:
            check(2, f"Train and evaluate (Error: {e})", False)

    # --- Exercise 3: Learning Rate Experiment ---
    try:
        result = learning_rate_experiment()
        if result is None:
            skip(3, "Learning rate experiment")
        else:
            check(3, "Learning rate experiment",
                  'results' in result
                  and 'suggested_lr' in result
                  and len(result['results']) == 4)
    except Exception as e:
        if not fastai_available:
            skip(3, "Learning rate experiment")
        else:
            check(3, f"Learning rate experiment (Error: {e})", False)

    # --- Exercise 4: Augmentation Comparison ---
    try:
        result = augmentation_comparison()
        if result is None:
            skip(4, "Augmentation comparison")
        else:
            check(4, "Augmentation comparison",
                  'no_aug_error' in result
                  and 'aug_error' in result
                  and 'improvement' in result)
    except Exception as e:
        if not fastai_available:
            skip(4, "Augmentation comparison")
        else:
            check(4, f"Augmentation comparison (Error: {e})", False)

    # --- Exercise 5: Export and Predict ---
    try:
        result = export_and_predict()
        if result is None:
            skip(5, "Export and predict on new data")
        else:
            check(5, "Export and predict on new data",
                  isinstance(result, list)
                  and len(result) == 10
                  and all('prediction' in r and 'confidence' in r for r in result))
    except Exception as e:
        if not fastai_available:
            skip(5, "Export and predict on new data")
        else:
            check(5, f"Export and predict (Error: {e})", False)

    # --- Exercise 6: fast.ai vs sklearn ---
    try:
        result = fastai_vs_sklearn()
        if result is None:
            skip(6, "fast.ai vs sklearn comparison")
        else:
            check(6, "fast.ai vs sklearn comparison",
                  'fastai_accuracy' in result
                  and 'sklearn_accuracy' in result
                  and 'winner' in result
                  and result['winner'] in ('fastai', 'sklearn'))
    except Exception as e:
        if not fastai_available:
            skip(6, "fast.ai vs sklearn comparison")
        else:
            check(6, f"fast.ai vs sklearn (Error: {e})", False)

    # --- Summary ---
    passed = sum(1 for _, _, s in results if s == "PASS")
    skipped = sum(1 for _, _, s in results if s == "SKIP")
    failed = sum(1 for _, _, s in results if s == "FAIL")

    print(f"\n{'=' * 60}")
    print(f"  Score: {passed}/{total} passed, {skipped} skipped, {failed} failed")

    if passed == total:
        print("  🎉 Perfect score! You've mastered Module 03b!")
    elif passed + skipped == total:
        print("  📓 Implement the skipped exercises in Jupyter to complete the module.")
    elif passed >= 4:
        print("  👏 Great progress! Finish the remaining exercises.")
    else:
        print("  📚 Review the notebooks and try again. You've got this!")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
