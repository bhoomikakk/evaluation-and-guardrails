# Test Set Review — Batch 3 of 5 (`q041`–`q060`)

Review each case below against the quoted source chunk text. Tell me any IDs to edit or confirm `Batch X approved`.
*(Do not worry about `held_out` leaking — reviewing labels is fine; just don't tune prompts or thresholds on `held_out`.)*

---

### q041 | `dev` | `answerable` (`two_chunk`, `hard`)
**Question:** My medical dataset has multiple rows per patient AND rare positive labels. Which CV splitter handles both constraints?
**Expected answer / rule:** `StratifiedGroupKFold`, because it combines `GroupKFold` (keeping every group/patient strictly within a single split to avoid overfitting to subject-specific features) with `StratifiedKFold` (preserving class distribution across folds).
**Required facts (soft check):** `StratifiedGroupKFold`, `single split`, `class`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0031]** (`cross_validation.rst` > Group K-fold)
> Section: Group K-fold
> 
> GroupKFold is a variation of K-fold which ensures that the same group is
> not represented in both testing and training sets. For example if the data is
> obtained from different subjects with several samples per-subject and if the
> model is flexible enough to learn from highly person specific features it
> could fail to generalize to new subjects. GroupKFold makes it possible
> to detect this kind of overfitting situations.
> 
> Imagine you have three subjects, each with an associated number from 1 to 3::
> 
>   >>> from sklearn.model_selection import GroupKFold
> 
>   >>> X = [0.1, 0.2, 2.2, 2.4, 2.3, 4.55, 5.8, 8.8, 9, 10]
>   >>> y = ["a", "b", "b", "b", "c", "c", "c", "d", "d", "d"]
>   >>> groups = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
> 
>   >>> gkf = GroupKFold(n_splits=3)
>   >>> for train, test in gkf.split(X, y, groups=groups):
>   ...     print("%s %s" % (train, test))
>   [0 1 2 3 4 5] [6 7 8 9]
>   [0 1 2 6 7 8 9] [3 4 5]
>   [3 4 5 6 7 8 9] [0 1 2]
>
> **[cross_validation_0033]** (`cross_validation.rst` > StratifiedGroupKFold)
> Section: StratifiedGroupKFold
> 
> StratifiedGroupKFold is a cross-validation scheme that combines both
> StratifiedKFold and GroupKFold. The idea is to try to
> preserve the distribution of classes in each split while keeping each group
> within a single split. That might be useful when you have an unbalanced
> dataset so that using just GroupKFold might produce skewed splits.
> 
> Example::
> 
>   >>> from sklearn.model_selection import StratifiedGroupKFold
>   >>> X = list(range(18))
>   >>> y = [1] * 6 + [0] * 12
>   >>> groups = [1, 2, 3, 3, 4, 4, 1, 1, 2, 2, 3, 4, 5, 5, 5, 6, 6, 6]
>   >>> sgkf = StratifiedGroupKFold(n_splits=3)
>   >>> for train, test in sgkf.split(X, y, groups=groups):
>   ...     print("%s %s" % (train, test))
>   [ 0  2  3  4  5  6  7 10 11 15 16 17] [ 1  8  9 12 13 14]
>   [ 0  1  4  5  6  7  8  9 11 12 13 14] [ 2  3 10 15 16 17]
>   [ 1  2  3  8  9 10 12 13 14 15 16 17] [ 0  4  5  6  7 11]
> 
> .. dropdown:: Implementation notes
> 
>   - With the current implementation full shuffle is not possible in most
>     scenarios. When shuffle=True, the following happens:
>

- [ ] Approved   |   Edit needed:

---

### q042 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** How does TimeSeriesSplit handle extra surplus samples that don't divide evenly across splits?
**Expected answer / rule:** It adds all surplus data to the first training partition (which is always used to train the model), and each successive training set is a superset of the previous ones.
**Required facts (soft check):** `first training`, `superset`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0042]** (`cross_validation.rst` > Time Series Split)
> Section: Time Series Split
> 
> TimeSeriesSplit is a variation of *k-fold* which
> returns first k folds as train set and the (k+1) th
> fold as test set. Note that unlike standard cross-validation methods,
> successive training sets are supersets of those that come before them.
> Also, it adds all surplus data to the first training partition, which
> is always used to train the model.
> 
> This class can be used to cross-validate time series data samples
> that are observed at fixed time intervals. Indeed, the folds must
> represent the same duration, in order to have comparable metrics across folds.
> 
> Example of 3-split time series cross-validation on a dataset with 6 samples::
> 
>   >>> from sklearn.model_selection import TimeSeriesSplit
> 
>   >>> X = np.array([[1, 2], [3, 4], [1, 2], [3, 4], [1, 2], [3, 4]])
>   >>> y = np.array([1, 2, 3, 4, 5, 6])
>   >>> tscv = TimeSeriesSplit(n_splits=3)
>   >>> print(tscv)
>   TimeSeriesSplit(gap=0, max_train_size=None, n_splits=3, test_size=None)
>   >>> for train, test in tscv.split(X):
>   ...     print("%s %s" % (train, test))
>   [0 1 2] [3]
>   [0 1 2 3] [4]
>   [0 1 2 3 4] [5]
> 
> Here is a visualization of the cross-validation behavior.
>

- [ ] Approved   |   Edit needed:

---

### q043 | `held_out` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Should I always shuffle my dataset before cross-validation—even for news articles ordered by publication date?
**Expected answer / rule:** No. Shuffling helps when samples are ordered by class label, but for non-i.i.d. time-ordered data like news articles, shuffling leaks nearby-in-time samples across train and validation, causing overfitting and inflated validation scores.
**Required facts (soft check):** `time`, `inflated`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0043]** (`cross_validation.rst` > A note on shuffling)
> Section: A note on shuffling
> 
> If the data ordering is not arbitrary (e.g. samples with the same class label
> are contiguous), shuffling it first may be essential to get a meaningful
> cross-validation result. However, the opposite may be true if the samples are not
> independently and identically distributed. For example, if samples correspond
> to news articles, and are ordered by their time of publication, then shuffling
> the data will likely lead to a model that is overfit and an inflated validation
> score: it will be tested on samples that are artificially similar (close in
> time) to training samples.
> 
> Some cross validation iterators, such as KFold, have an inbuilt option
> to shuffle the data indices before splitting them. Note that:
>

- [ ] Approved   |   Edit needed:

---

### q044 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** What is the null hypothesis tested by permutation_test_score?
**Expected answer / rule:** That the estimator fails to leverage any statistical dependency between the features and the targets to make correct predictions on left-out data. Its p-value is the fraction of shuffled-target permutations scoring at least as well as the true score.
**Required facts (soft check):** `null hypothesis`, `p-value`, `dependency`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0046]** (`cross_validation.rst` > Permutation test score)
> Section: Permutation test score
> 
> sklearn.model_selection.permutation_test_score offers another way
> to evaluate the performance of a predictor. It provides a
> permutation-based p-value, which represents how likely an observed performance of the
> estimator would be obtained by chance. The null hypothesis in this test is
> that the estimator fails to leverage any statistical dependency between the
> features and the targets to make correct predictions on left-out data.
> sklearn.model_selection.permutation_test_score generates a null
> distribution by calculating `n_permutations` different permutations of the
> data. In each permutation the target values are randomly shuffled, thereby removing
> any dependency between the features and the targets. The p-value output is the fraction
> of permutations whose cross-validation score is better or equal than the true score
> without permuting targets. For reliable results `n_permutations` should typically be
> larger than 100 and `cv` between 3-10 folds.
>

- [ ] Approved   |   Edit needed:

---

### q045 | `held_out` | `answerable` (`single_chunk`, `easy`)
**Question:** What cross-validation helper gives the exact same splits as LeavePGroupsOut with n_groups=1?
**Expected answer / rule:** `LeaveOneGroupOut` (and it matches `GroupKFold` when the number of splits equals the number of groups).
**Required facts (soft check):** `LeaveOneGroupOut`, `n_groups=1`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0035]** (`cross_validation.rst` > Leave One Group Out)
> Section: Leave One Group Out
> 
> LeaveOneGroupOut is a cross-validation scheme where each split holds
> out samples belonging to one specific group. Group information is
> provided via an array that encodes the group of each sample.
> 
> Each training set is thus constituted by all the samples except the ones
> related to a specific group. This is the same as LeavePGroupsOut with
> `n_groups=1` and the same as GroupKFold with `n_splits` equal to the
> number of unique labels passed to the `groups` parameter.
> 
> For example, in the cases of multiple experiments, LeaveOneGroupOut
> can be used to create a cross-validation based on the different experiments:
> we create a training set using the samples of all the experiments except one::
> 
>   >>> from sklearn.model_selection import LeaveOneGroupOut
> 
>   >>> X = [1, 5, 10, 50, 60, 70, 80]
>   >>> y = [0, 1, 1, 2, 2, 2, 2]
>   >>> groups = [1, 1, 2, 2, 3, 3, 3]
>   >>> logo = LeaveOneGroupOut()
>   >>> for train, test in logo.split(X, y, groups=groups):
>   ...     print("%s %s" % (train, test))
>   [2 3 4 5 6] [0 1]
>   [0 1 4 5 6] [2 3]
>   [0 1 2 3] [4 5 6]
>

- [ ] Approved   |   Edit needed:

---

### q046 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** What are the three APIs scikit-learn offers to evaluate model predictions?
**Expected answer / rule:** 1) Estimator `score` method, 2) the `scoring` parameter on CV/model-selection tools, and 3) metric functions in `sklearn.metrics`.
**Required facts (soft check):** `score`, `scoring`, `sklearn.metrics`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0008]** (`model_evaluation.rst` > Scoring API overview)
> Section: Scoring API overview
> 
> There are 3 different APIs for evaluating the quality of a model's
> predictions:
> 
> * **Estimator score method**: Estimators have a `score` method providing a
>   default evaluation criterion for the problem they are designed to solve.
>   Most commonly this is accuracy for classifiers and the
>   coefficient of determination (R^2) for regressors.
>   Details for each estimator can be found in its documentation.
> 
> * **Scoring parameter**: Model-evaluation tools that use
>   cross-validation (such as
>   model_selection.GridSearchCV, model_selection.validation_curve and
>   linear_model.LogisticRegressionCV) rely on an internal *scoring* strategy.
>   This can be specified using the `scoring` parameter of that tool and is discussed
>   in the section scoring_parameter.
> 
> * **Metric functions**: The sklearn.metrics module implements functions
>   assessing prediction error for specific purposes. These metrics are detailed
>   in sections on classification_metrics,
>   multilabel_ranking_metrics, regression_metrics and
>   clustering_metrics.
> 
> Finally, dummy_estimators are useful to get a baseline
> value of those metrics for random predictions.
>

- [ ] Approved   |   Edit needed:

---

### q047 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** I want to use fbeta_score with beta=2 inside cross_val_score's scoring parameter. Why can't I just pass a string name?
**Expected answer / rule:** Because metrics needing extra user-settable parameters (like `fbeta_score`'s `beta`, `mean_tweedie_deviance`'s `power`, or `mean_pinball_loss`'s `alpha`) aren't predefined named scorers. Wrap them with `make_scorer(fbeta_score, beta=2)`.
**Required facts (soft check):** `make_scorer`, `beta=2`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0018]** (`model_evaluation.rst` > Adapting predefined metrics via `make_scorer`)
> Section: Adapting predefined metrics via `make_scorer`
> 
> The following metric functions are not implemented as named scorers,
> sometimes because they require additional parameters, such as
> fbeta_score. They cannot be passed to the `scoring`
> parameters; instead their callable needs to be passed to
> make_scorer together with the value of the user-settable
> parameters.
> 
> =====================================  =========  ==============================================
> Function                               Parameter  Example usage
> =====================================  =========  ==============================================
> **Classification**
> metrics.fbeta_score            `beta`   `make_scorer(fbeta_score, beta=2)`
> 
> **Regression**
> metrics.mean_tweedie_deviance  `power`  `make_scorer(mean_tweedie_deviance, power=1.5)`
> metrics.mean_pinball_loss      `alpha`  `make_scorer(mean_pinball_loss, alpha=0.95)`
> metrics.d2_tweedie_score       `power`  `make_scorer(d2_tweedie_score, power=1.5)`
> metrics.d2_pinball_score       `alpha`  `make_scorer(d2_pinball_score, alpha=0.95)`
> =====================================  =========  ==============================================
>

- [ ] Approved   |   Edit needed:

---

### q048 | `dev` | `answerable` (`two_chunk`, `medium`)
**Question:** How do I pass multiple scoring metrics to cross_validate or GridSearchCV?
**Expected answer / rule:** Either as an iterable of metric string names (e.g. `['accuracy', 'precision']`) or as a dictionary mapping custom scorer names to scorer functions or predefined strings.
**Required facts (soft check):** `iterable`, `dict`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0024]** (`model_evaluation.rst` > Using multiple metric evaluation)
> Section: Using multiple metric evaluation
> 
> Scikit-learn also permits evaluation of multiple metrics in `GridSearchCV`,
> `RandomizedSearchCV` and `cross_validate`.
> 
> There are three ways to specify multiple scoring metrics for the `scoring`
> parameter:
> 
> - As an iterable of string metrics::
> 
>     >>> scoring = ['accuracy', 'precision']
> 
> - As a `dict` mapping the scorer name to the scoring function::
> 
>     >>> from sklearn.metrics import accuracy_score
>     >>> from sklearn.metrics import make_scorer
>     >>> scoring = {'accuracy': make_scorer(accuracy_score),
>     ...            'prec': 'precision'}
> 
>   Note that the dict values can either be scorer functions or one of the
>   predefined metric strings.
>
> **[cross_validation_0010]** (`cross_validation.rst` > The cross_validate function and multiple metric evaluation)
> Section: The cross_validate function and multiple metric evaluation
> 
> The cross_validate function differs from cross_val_score in
> two ways:
> 
> - It allows specifying multiple metrics for evaluation.
> 
> - It returns a dict containing fit-times, score-times
>   (and optionally training scores, fitted estimators, train-test split indices)
>   in addition to the test score.
> 
> For single metric evaluation, where the scoring parameter is a string,
> callable or None, the keys will be - `['test_score', 'fit_time', 'score_time']`
> 
> And for multiple metric evaluation, the return value is a dict with the
> following keys -
> `['test_<scorer1_name>', 'test_<scorer2_name>', 'test_<scorer...>', 'fit_time', 'score_time']`
> 
> `return_train_score` is set to `False` by default to save computation time.
> To evaluate the scores on the training set as well you need to set it to
> `True`. You may also retain the estimator fitted on each training set by
> setting `return_estimator=True`. Similarly, you may set
> `return_indices=True` to retain the training and testing indices used to split
> the dataset into train and test sets for each cv split.
>

- [ ] Approved   |   Edit needed:

---

### q049 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How does accuracy_score behave on multilabel classification?
**Expected answer / rule:** It computes subset accuracy: a sample scores 1.0 only if the entire predicted label set matches the true label set exactly; otherwise it scores 0.0.
**Required facts (soft check):** `subset accuracy`, `1.0`, `0.0`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0031]** (`model_evaluation.rst` > Accuracy score)
> Section: Accuracy score
> 
> The accuracy_score function computes the
> `accuracy <https://en.wikipedia.org/wiki/Accuracy_and_precision>`_, either the fraction
> (default) or the count (normalize=False) of correct predictions.
> 
> In multilabel classification, the function returns the subset accuracy. If
> the entire set of predicted labels for a sample strictly match with the true
> set of labels, then the subset accuracy is 1.0; otherwise it is 0.0.
> 
> If \hat{y}_i is the predicted value of
> the i-th sample and y_i is the corresponding true value,
> then the fraction of correct predictions over n_\text{samples} is
> defined as
> 
> .. math::
> 
>   \texttt{accuracy}(y, \hat{y}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} 1(\hat{y}_i = y_i)
> 
> where 1(x) is the `indicator function
> <https://en.wikipedia.org/wiki/Indicator_function>`_.
> 
>   >>> import numpy as np
>   >>> from sklearn.metrics import accuracy_score
>   >>> y_pred = [0, 2, 1, 3]
>   >>> y_true = [0, 1, 2, 3]
>   >>> accuracy_score(y_true, y_pred)
>   0.5
>   >>> accuracy_score(y_true, y_pred, normalize=False)
>   2.0
> 
> In the multilabel case with binary label indicators::
> 
>   >>> accuracy_score(np.array([[0, 1], [1, 1]]), np.ones((2, 2)))
>   0.5
>

- [ ] Approved   |   Edit needed:

---

### q050 | `held_out` | `answerable` (`two_chunk`, `medium`)
**Question:** Can top_k_accuracy_score be used on multilabel problems, and how does it relate to accuracy_score?
**Expected answer / rule:** No—`top_k_accuracy_score` supports binary and multiclass classification, not multilabel. When `k = 1`, it reduces to standard `accuracy_score`.
**Required facts (soft check):** `not`, `multilabel`, `k = 1`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0031]** (`model_evaluation.rst` > Accuracy score)
> Section: Accuracy score
> 
> The accuracy_score function computes the
> `accuracy <https://en.wikipedia.org/wiki/Accuracy_and_precision>`_, either the fraction
> (default) or the count (normalize=False) of correct predictions.
> 
> In multilabel classification, the function returns the subset accuracy. If
> the entire set of predicted labels for a sample strictly match with the true
> set of labels, then the subset accuracy is 1.0; otherwise it is 0.0.
> 
> If \hat{y}_i is the predicted value of
> the i-th sample and y_i is the corresponding true value,
> then the fraction of correct predictions over n_\text{samples} is
> defined as
> 
> .. math::
> 
>   \texttt{accuracy}(y, \hat{y}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} 1(\hat{y}_i = y_i)
> 
> where 1(x) is the `indicator function
> <https://en.wikipedia.org/wiki/Indicator_function>`_.
> 
>   >>> import numpy as np
>   >>> from sklearn.metrics import accuracy_score
>   >>> y_pred = [0, 2, 1, 3]
>   >>> y_true = [0, 1, 2, 3]
>   >>> accuracy_score(y_true, y_pred)
>   0.5
>   >>> accuracy_score(y_true, y_pred, normalize=False)
>   2.0
> 
> In the multilabel case with binary label indicators::
> 
>   >>> accuracy_score(np.array([[0, 1], [1, 1]]), np.ones((2, 2)))
>   0.5
>
> **[model_evaluation_0033]** (`model_evaluation.rst` > Top-k accuracy score)
> Section: Top-k accuracy score
> 
> The top_k_accuracy_score function is a generalization of
> accuracy_score. The difference is that a prediction is considered
> correct as long as the true label is associated with one of the `k` highest
> predicted scores. accuracy_score is the special case of `k = 1`.
> 
> The function covers the binary and multiclass classification cases but not the
> multilabel case.
> 
> If \hat{f}_{i,j} is the predicted class for the i-th sample
> corresponding to the j-th largest predicted score and y_i is the
> corresponding true value, then the fraction of correct predictions over
> n_\text{samples} is defined as
> 
> .. math::
> 
>    \texttt{top-k accuracy}(y, \hat{f}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} \sum_{j=1}^{k} 1(\hat{f}_{i,j} = y_i)
> 
> where k is the number of guesses allowed and 1(x) is the
> `indicator function <https://en.wikipedia.org/wiki/Indicator_function>`_.
>

- [ ] Approved   |   Edit needed:

---

### q051 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** When does balanced_accuracy_score give the exact same number as accuracy_score?
**Expected answer / rule:** On balanced datasets (where classes have equal prevalence). Otherwise, it takes the macro-average of recall per class to avoid inflated estimates on imbalanced data.
**Required facts (soft check):** `balanced`, `recall`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0035]** (`model_evaluation.rst` > Balanced accuracy score)
> Section: Balanced accuracy score
> 
> The balanced_accuracy_score function computes the `balanced accuracy
> <https://en.wikipedia.org/wiki/Accuracy_and_precision>`_, which avoids inflated
> performance estimates on imbalanced datasets. It is the macro-average of recall
> scores per class or, equivalently, raw accuracy where each sample is weighted
> according to the inverse prevalence of its true class.
> Thus for balanced datasets, the score is equal to accuracy.
> 
> In the binary case, balanced accuracy is equal to the arithmetic mean of
> `sensitivity <https://en.wikipedia.org/wiki/Sensitivity_and_specificity>`_
> (true positive rate) and `specificity
> <https://en.wikipedia.org/wiki/Sensitivity_and_specificity>`_ (true negative
> rate), or the area under the ROC curve with binary predictions rather than
> scores:
> 
> .. math::
> 
>    \texttt{balanced-accuracy} = \frac{1}{2}\left( \frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right )
> 
> If the classifier performs equally well on either class, this term reduces to
> the conventional accuracy (i.e., the number of correct predictions divided by
> the total number of predictions).
>

- [ ] Approved   |   Edit needed:

---

### q052 | `dev` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Is cohen_kappa_score designed mainly to score a classifier's predictions against ground-truth labels?
**Expected answer / rule:** No. Cohen's kappa is intended to measure agreement between different human annotators, not a classifier versus ground truth. Scores range from -1 to 1, with values above 0.8 generally considered good agreement.
**Required facts (soft check):** `human annotators`, `ground truth`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0040]** (`model_evaluation.rst` > Cohen's kappa)
> Section: Cohen's kappa
> 
> The function cohen_kappa_score computes `Cohen's kappa
> <https://en.wikipedia.org/wiki/Cohen%27s_kappa>`_ statistic.
> This measure is intended to compare labelings by different human annotators,
> not a classifier versus a ground truth.
> 
> The kappa score is a number between -1 and 1.
> Scores above .8 are generally considered good agreement;
> zero or lower means no agreement (practically random labels).
> 
> Kappa scores can be computed for binary or multiclass problems,
> but not for multilabel problems (except by manually computing a per-label score)
> and not for more than two annotators.
> 
>   >>> from sklearn.metrics import cohen_kappa_score
>   >>> labeling1 = [2, 0, 2, 2, 0, 1]
>   >>> labeling2 = [0, 0, 2, 2, 0, 2]
>   >>> cohen_kappa_score(labeling1, labeling2)
>   0.4285714285714286
>

- [ ] Approved   |   Edit needed:

---

### q053 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** In scikit-learn's confusion_matrix, do rows represent true classes or predicted classes?
**Expected answer / rule:** Each row corresponds to the true class (entry `i, j` is observations actually in group `i` predicted as group `j`).
**Required facts (soft check):** `row`, `true class`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0041]** (`model_evaluation.rst` > Confusion matrix)
> Section: Confusion matrix
> 
> The confusion_matrix function evaluates
> classification accuracy by computing the `confusion matrix
> <https://en.wikipedia.org/wiki/Confusion_matrix>`_ with each row corresponding
> to the true class (Wikipedia and other references may use different convention
> for axes).
> 
> By definition, entry i, j in a confusion matrix is
> the number of observations actually in group i, but
> predicted to be in group j. Here is an example::
> 
>   >>> from sklearn.metrics import confusion_matrix
>   >>> y_true = [2, 0, 2, 2, 0, 1]
>   >>> y_pred = [0, 0, 2, 2, 0, 2]
>   >>> confusion_matrix(y_true, y_pred)
>   array([[2, 0, 0],
>          [0, 0, 1],
>          [1, 0, 2]])
> 
> ConfusionMatrixDisplay can be used to visually represent a confusion
> matrix as shown in the
> sphx_glr_auto_examples_model_selection_plot_confusion_matrix.py
> example, which creates the following figure:
> 
> The parameter `normalize` allows to report ratios instead of counts. The
> confusion matrix can be normalized in 3 different ways: `'pred'`, `'true'`,
> and `'all'` which will divide the counts by the sum of each columns, rows, or
> the entire matrix, respectively.
>

- [ ] Approved   |   Edit needed:

---

### q054 | `held_out` | `answerable` (`single_chunk`, `easy`)
**Question:** What is the intuitive difference between precision and recall?
**Expected answer / rule:** Precision is a classifier's ability not to label a negative sample as positive, while recall is its ability to find all positive samples.
**Required facts (soft check):** `negative`, `positive`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0048]** (`model_evaluation.rst` > Precision, recall and F-measures)
> Section: Precision, recall and F-measures
> 
> Intuitively, `precision
> <https://en.wikipedia.org/wiki/Precision_and_recall#Precision>`_ is the ability
> of the classifier not to label as positive a sample that is negative, and
> `recall <https://en.wikipedia.org/wiki/Precision_and_recall#Recall>`_ is the
> ability of the classifier to find all the positive samples.
> 
> The  `F-measure <https://en.wikipedia.org/wiki/F1_score>`_
> (F_\beta and F_1 measures) can be interpreted as a weighted
> harmonic mean of the precision and recall. A
> F_\beta measure reaches its best value at 1 and its worst score at 0.
> With \beta = 1,  F_\beta and
> F_1  are equivalent, and the recall and the precision are equally important.
> 
> The precision_recall_curve computes a precision-recall curve
> from the ground truth label and a score given by the classifier
> by varying a decision threshold.
> 
> The average_precision_score function computes the
> `average precision <https://en.wikipedia.org/w/index.php?title=Information_retrieval&oldid=793358396#Average_precision>`_
> (AP) from prediction scores. The value is between 0 and 1 and higher is better.
> AP is defined as
> 
> .. math::
>     \text{AP} = \sum_n (R_n - R_{n-1}) P_n
>

- [ ] Approved   |   Edit needed:

---

### q055 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** What input type do log_loss and brier_score_loss evaluate instead of discrete predicted class labels?
**Expected answer / rule:** Probability estimates (such as `predict_proba` outputs).
**Required facts (soft check):** `probability`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0068]** (`model_evaluation.rst` > Log loss)
> Section: Log loss
> 
> Log loss, also called logistic regression loss or
> cross-entropy loss, is defined on probability estimates.  It is
> commonly used in (multinomial) logistic regression and neural networks, as well
> as in some variants of expectation-maximization, and can be used to evaluate the
> probability outputs (`predict_proba`) of a classifier instead of its
> discrete predictions.
> 
> For binary classification with a true label y \in \{0,1\}
> and a probability estimate \hat{p} \approx \operatorname{Pr}(y = 1),
> the log loss per sample is the negative log-likelihood
> of the classifier given the true label:
> 
> .. math::
> 
>     L_{\log}(y, \hat{p}) = -\log \operatorname{Pr}(y|\hat{p}) = -(y \log (\hat{p}) + (1 - y) \log (1 - \hat{p}))
> 
> This extends to the multiclass case as follows.
> Let the true labels for a set of samples
> be encoded as a 1-of-K binary indicator matrix Y,
> i.e., y_{i,k} = 1 if sample i has label k
> taken from a set of K labels.
> Let \hat{P} be a matrix of probability estimates,
> with elements \hat{p}_{i,k} \approx \operatorname{Pr}(y_{i,k} = 1).
> Then the log loss of the whole set is
>
> **[model_evaluation_0094]** (`model_evaluation.rst` > Brier score loss)
> Section: Brier score loss
> 
> The brier_score_loss function computes the `Brier score
> <https://en.wikipedia.org/wiki/Brier_score>`_ for binary and multiclass
> probabilistic predictions and is equivalent to the mean squared error.
> Quoting Wikipedia:
> 
>     "The Brier score is a strictly proper scoring rule that measures the accuracy of
>     probabilistic predictions. [...] [It] is applicable to tasks in which predictions
>     must assign probabilities to a set of mutually exclusive discrete outcomes or
>     classes."
> 
> Let the true labels for a set of N data points be encoded as a 1-of-K binary
> indicator matrix Y, i.e., y_{i,k} = 1 if sample i has
> label k taken from a set of K labels. Let \hat{P} be a matrix
> of probability estimates with elements \hat{p}_{i,k} \approx \operatorname{Pr}(y_{i,k} = 1).
> Following the original definition by [Brier1950]_, the Brier score is given by:
> 
> .. math::
> 
>   BS(Y, \hat{P}) = \frac{1}{N}\sum_{i=0}^{N-1}\sum_{k=0}^{K-1}(y_{i,k} - \hat{p}_{i,k})^{2}
>

- [ ] Approved   |   Edit needed:

---

### q056 | `dev` | `answerable` (`two_chunk`, `medium`)
**Question:** When are r2_score and explained_variance_score identical, and which one should you usually prefer?
**Expected answer / rule:** They are identical when prediction residuals have zero mean. In general, prefer `r2_score` because `explained_variance_score` does not account for systematic offset in predictions.
**Required facts (soft check):** `zero mean`, `systematic offset`, `r2_score`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0121]** (`model_evaluation.rst` > R² score, the coefficient of determination)
> Section: R² score, the coefficient of determination
> 
> Note: when the prediction residuals have zero mean, the R^2 score and
> the explained_variance_score are identical.
> 
> If \hat{y}_i is the predicted value of the i-th sample
> and y_i is the corresponding true value for total n samples,
> the estimated R^2 is defined as:
> 
> .. math::
> 
>   R^2(y, \hat{y}) = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
> 
> where \bar{y} = \frac{1}{n} \sum_{i=1}^{n} y_i and \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{n} \epsilon_i^2.
> 
> Note that r2_score calculates unadjusted R^2 without correcting for
> bias in sample variance of y.
> 
> In the particular case where the true target is constant, the R^2 score is
> not finite: it is either `NaN` (perfect predictions) or `-Inf` (imperfect
> predictions). Such non-finite scores may prevent correct model optimization
> such as grid-search cross-validation to be performed correctly. For this reason
> the default behaviour of r2_score is to replace them with 1.0 (perfect
> predictions) or 0.0 (imperfect predictions). If `force_finite`
> is set to `False`, this score falls back on the original R^2 definition.
>
> **[model_evaluation_0133]** (`model_evaluation.rst` > Explained variance score)
> Section: Explained variance score
> 
> The explained_variance_score computes the `explained variance
> regression score <https://en.wikipedia.org/wiki/Explained_variation>`_.
> 
> If \hat{y} is the estimated target output, y the corresponding
> (correct) target output, and Var is `Variance
> <https://en.wikipedia.org/wiki/Variance>`_, the square of the standard deviation,
> then the explained variance is estimated as follow:
> 
> .. math::
> 
>   explained\_{}variance(y, \hat{y}) = 1 - \frac{Var\{ y - \hat{y}\}}{Var\{y\}}
> 
> The best possible score is 1.0, lower values are worse.
> 
> .. topic:: Link to r2_score
> 
>     The difference between the explained variance score and the r2_score
>     is that the explained variance score does not account for
>     systematic offset in the prediction. For this reason, the
>     r2_score should be preferred in general.
>

- [ ] Approved   |   Edit needed:

---

### q057 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** Which regression error metric is robust to outliers by taking the median of absolute residuals?
**Expected answer / rule:** `median_absolute_error` (MedAE).
**Required facts (soft check):** `median_absolute_error`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0131]** (`model_evaluation.rst` > Median absolute error)
> Section: Median absolute error
> 
> The median_absolute_error is particularly interesting because it is
> robust to outliers. The loss is calculated by taking the median of all absolute
> differences between the target and the prediction.
> 
> If \hat{y}_i is the predicted value of the i-th sample
> and y_i is the corresponding true value, then the median absolute error
> (MedAE) estimated over n_{\text{samples}} is defined as
> 
> .. math::
> 
>   \text{MedAE}(y, \hat{y}) = \text{median}(\mid y_1 - \hat{y}_1 \mid, \ldots, \mid y_n - \hat{y}_n \mid).
> 
> The median_absolute_error does not support multioutput.
> 
> Here is a small example of usage of the median_absolute_error
> function::
> 
>   >>> from sklearn.metrics import median_absolute_error
>   >>> y_true = [3, -0.5, 2, 7]
>   >>> y_pred = [2.5, 0.0, 2, 8]
>   >>> median_absolute_error(y_true, y_pred)
>   0.5
>

- [ ] Approved   |   Edit needed:

---

### q058 | `held_out` | `answerable` (`two_chunk`, `hard`)
**Question:** For quantile regression, when does mean_pinball_loss match half of mean_absolute_error?
**Expected answer / rule:** When the quantile parameter `alpha` is set to `0.5`.
**Required facts (soft check):** `0.5`, `alpha`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0123]** (`model_evaluation.rst` > Mean absolute error)
> Section: Mean absolute error
> 
> The mean_absolute_error function computes `mean absolute
> error <https://en.wikipedia.org/wiki/Mean_absolute_error>`_, a risk
> metric corresponding to the expected value of the absolute error loss or
> l1-norm loss.
> 
> If \hat{y}_i is the predicted value of the i-th sample,
> and y_i is the corresponding true value, then the mean absolute error
> (MAE) estimated over n_{\text{samples}} is defined as
> 
> .. math::
> 
>   \text{MAE}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} \left| y_i - \hat{y}_i \right|.
> 
> Here is a small example of usage of the mean_absolute_error function::
> 
>   >>> from sklearn.metrics import mean_absolute_error
>   >>> y_true = [3, -0.5, 2, 7]
>   >>> y_pred = [2.5, 0.0, 2, 8]
>   >>> mean_absolute_error(y_true, y_pred)
>   0.5
>   >>> y_true = [[0.5, 1], [-1, 1], [7, -6]]
>   >>> y_pred = [[0, 2], [-1, 2], [8, -5]]
>   >>> mean_absolute_error(y_true, y_pred)
>   0.75
>   >>> mean_absolute_error(y_true, y_pred, multioutput='raw_values')
>   array([0.5, 1. ])
>   >>> mean_absolute_error(y_true, y_pred, multioutput=[0.3, 0.7])
>   0.85
>
> **[model_evaluation_0139]** (`model_evaluation.rst` > Pinball loss)
> Section: Pinball loss
> 
> The mean_pinball_loss function is used to evaluate the predictive
> performance of `quantile regression
> <https://en.wikipedia.org/wiki/Quantile_regression>`_ models.
> 
> .. math::
> 
>   \text{pinball}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1}  \alpha \max(y_i - \hat{y}_i, 0) + (1 - \alpha) \max(\hat{y}_i - y_i, 0)
> 
> The value of pinball loss is equivalent to half of mean_absolute_error when the quantile
> parameter `alpha` is set to 0.5.
> 
> Here is a small example of usage of the mean_pinball_loss function::
> 
>   >>> from sklearn.metrics import mean_pinball_loss
>   >>> y_true = [1, 2, 3]
>   >>> mean_pinball_loss(y_true, [0, 2, 3], alpha=0.1)
>   0.033
>   >>> mean_pinball_loss(y_true, [1, 2, 4], alpha=0.1)
>   0.3
>   >>> mean_pinball_loss(y_true, [0, 2, 3], alpha=0.9)
>   0.3
>   >>> mean_pinball_loss(y_true, [1, 2, 4], alpha=0.9)
>   0.033
>   >>> mean_pinball_loss(y_true, y_true, alpha=0.1)
>   0.0
>   >>> mean_pinball_loss(y_true, y_true, alpha=0.9)
>   0.0
> 
> It is possible to build a scorer object with a specific choice of `alpha`::
> 
>   >>> from sklearn.metrics import make_scorer
>   >>> mean_pinball_loss_95p = make_scorer(mean_pinball_loss, alpha=0.95)
>

- [ ] Approved   |   Edit needed:

---

### q059 | `held_out` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Does DummyClassifier look at feature values X when using strategy='stratified' or 'most_frequent'?
**Expected answer / rule:** No. For all `DummyClassifier` strategies (`stratified`, `most_frequent`, `prior`, `uniform`, `constant`), the `predict` method completely ignores the input data.
**Required facts (soft check):** `ignores`, `input data`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0151]** (`model_evaluation.rst` > Dummy estimators)
> Section: Dummy estimators
> 
> When doing supervised learning, a simple sanity check consists of comparing
> one's estimator against simple rules of thumb. DummyClassifier
> implements several such simple strategies for classification:
> 
> - `stratified` generates random predictions by respecting the training
>   set class distribution.
> - `most_frequent` always predicts the most frequent label in the training set.
> - `prior` always predicts the class that maximizes the class prior
>   (like `most_frequent`) and `predict_proba` returns the class prior.
> - `uniform` generates predictions uniformly at random.
> - `constant` always predicts a constant label that is provided by the user.
>    A major motivation of this method is F1-scoring, when the positive class
>    is in the minority.
> 
> Note that with all these strategies, the `predict` method completely ignores
> the input data!
> 
> To illustrate DummyClassifier, first let's create an imbalanced
> dataset::
> 
>   >>> from sklearn.datasets import load_iris
>   >>> from sklearn.model_selection import train_test_split
>   >>> X, y = load_iris(return_X_y=True)
>   >>> y[y != 1] = -1
>   >>> X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
>

- [ ] Approved   |   Edit needed:

---

### q060 | `held_out` | `answerable` (`single_chunk`, `easy`)
**Question:** What does max_error measure, and what is its value for a perfectly fitted single-output regressor?
**Expected answer / rule:** It measures the worst-case (maximum) absolute residual error between true and predicted values; for a perfect fit on the training set it equals `0`.
**Required facts (soft check):** `worst case`, `0`
**Expected refusal:** `False`

**Source chunk text:**
> **[model_evaluation_0132]** (`model_evaluation.rst` > Max error)
> Section: Max error
> 
> The max_error function computes the maximum `residual error
> <https://en.wikipedia.org/wiki/Errors_and_residuals>`_ , a metric
> that captures the worst case error between the predicted value and
> the true value. In a perfectly fitted single output regression
> model, `max_error` would be `0` on the training set and though this
> would be highly unlikely in the real world, this metric shows the
> extent of error that the model had when it was fitted.
> 
> If \hat{y}_i is the predicted value of the i-th sample,
> and y_i is the corresponding true value, then the max error is
> defined as
> 
> .. math::
> 
>   \text{Max Error}(y, \hat{y}) = \max(| y_i - \hat{y}_i |)
> 
> Here is a small example of usage of the max_error function::
> 
>   >>> from sklearn.metrics import max_error
>   >>> y_true = [3, 2, 7, 1]
>   >>> y_pred = [9, 2, 7, 1]
>   >>> max_error(y_true, y_pred)
>   6.0
> 
> The max_error does not support multioutput.
>

- [ ] Approved   |   Edit needed:
