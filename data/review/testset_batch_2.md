# Test Set Review — Batch 2 of 5 (`q021`–`q040`)

Review each case below against the quoted source chunk text. Tell me any IDs to edit or confirm `Batch X approved`.
*(Do not worry about `held_out` leaking — reviewing labels is fine; just don't tune prompts or thresholds on `held_out`.)*

---

### q021 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** What is the quick difference between Pipeline(...) and make_pipeline(...)?
**Expected answer / rule:** `Pipeline` takes an explicit list of `(name, estimator)` pairs, whereas `make_pipeline` accepts estimators directly as positional arguments and generates step names automatically.
**Required facts (soft check):** `make_pipeline`, `names automatically`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0004]** (`compose.rst` > Usage)
> Section: Usage
> 
> Build a pipeline
> ................
> 
> The Pipeline is built using a list of `(key, value)` pairs, where
> the `key` is a string containing the name you want to give this step and `value`
> is an estimator object::
> 
>     >>> from sklearn.pipeline import Pipeline
>     >>> from sklearn.svm import SVC
>     >>> from sklearn.decomposition import PCA
>     >>> estimators = [('reduce_dim', PCA()), ('clf', SVC())]
>     >>> pipe = Pipeline(estimators)
>     >>> pipe
>     Pipeline(steps=[('reduce_dim', PCA()), ('clf', SVC())])
> 
> .. dropdown:: Shorthand version using make_pipeline
> 
>   The utility function make_pipeline is a shorthand
>   for constructing pipelines;
>   it takes a variable number of estimators and returns a pipeline,
>   filling in the names automatically::
> 
>       >>> from sklearn.pipeline import make_pipeline
>       >>> make_pipeline(PCA(), SVC())
>       Pipeline(steps=[('pca', PCA()), ('svc', SVC())])
> 
> Access pipeline steps
> .....................
>

- [ ] Approved   |   Edit needed:

---

### q022 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How do I update a hyperparameter like C of a step named 'clf' inside a Pipeline?
**Expected answer / rule:** Use double-underscore `<estimator>__<parameter>` notation with `set_params`, e.g. `pipe.set_params(clf__C=10)`.
**Required facts (soft check):** `clf__C`, `__`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0007]** (`compose.rst` > Usage)
> Section: Usage
> 
> Access to nested parameters
> ...........................
> 
> It is common to adjust the parameters of an estimator within a pipeline. This parameter
> is therefore nested because it belongs to a particular sub-step. Parameters of the
> estimators in the pipeline are accessible using the `<estimator>__<parameter>`
> syntax::
> 
>     >>> pipe = Pipeline(steps=[("reduce_dim", PCA()), ("clf", SVC())])
>     >>> pipe.set_params(clf__C=10)
>     Pipeline(steps=[('reduce_dim', PCA()), ('clf', SVC(C=10))])
> 
> .. dropdown:: When does it matter?
>

- [ ] Approved   |   Edit needed:

---

### q023 | `held_out` | `answerable` (`single_chunk`, `medium`)
**Question:** How can I inspect which feature names reach the final estimator in a Pipeline?
**Expected answer / rule:** Slice the pipeline to exclude the last step and call `get_feature_names_out()`, e.g. `pipe[:-1].get_feature_names_out()`.
**Required facts (soft check):** `get_feature_names_out`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0006]** (`compose.rst` > Usage)
> Section: Usage
> 
> Tracking feature names in a pipeline
> ....................................
> 
> To enable model inspection, sklearn.pipeline.Pipeline has a
> `get_feature_names_out()` method, just like all transformers. You can use
> pipeline slicing to get the feature names going into each step::
> 
>     >>> from sklearn.datasets import load_iris
>     >>> from sklearn.linear_model import LogisticRegression
>     >>> from sklearn.feature_selection import SelectKBest
>     >>> iris = load_iris()
>     >>> pipe = Pipeline(steps=[
>     ...    ('select', SelectKBest(k=2)),
>     ...    ('clf', LogisticRegression())])
>     >>> pipe.fit(iris.data, iris.target)
>     Pipeline(steps=[('select', SelectKBest(...)), ('clf', LogisticRegression(...))])
>     >>> pipe[:-1].get_feature_names_out()
>     array(['x2', 'x3'], ...)
> 
> .. dropdown:: Customize feature names
> 
>   You can also provide custom feature names for the input data using
>   `get_feature_names_out`::
> 
>       >>> pipe[:-1].get_feature_names_out(iris.feature_names)
>       array(['petal length (cm)', 'petal width (cm)'], ...)
> 
> Access to nested parameters
> ...........................
>

- [ ] Approved   |   Edit needed:

---

### q024 | `dev` | `answerable` (`false_premise_correction`, `hard`)
**Question:** When I set memory=cachedir on a Pipeline, does it cache the final classifier's fit step too?
**Expected answer / rule:** No. Setting `memory` caches each transformer step after `fit` to avoid repeated computation, but the last step of a `Pipeline` is never cached—even if it is a transformer.
**Required facts (soft check):** `last step`, `never be cached`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0010]** (`compose.rst` > Caching transformers: avoid repeated computation)
> Section: Caching transformers: avoid repeated computation
> 
> Fitting transformers may be computationally expensive. With its
> `memory` parameter set, Pipeline will cache each transformer
> after calling `fit`.
> This feature is used to avoid computing the fit transformers within a pipeline
> if the parameters and input data are identical. A typical example is the case of
> a grid search in which the transformers can be fitted only once and reused for
> each configuration. The last step will never be cached, even if it is a transformer.
>

- [ ] Approved   |   Edit needed:

---

### q025 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** What types of values can I pass to the memory parameter of Pipeline to enable caching?
**Expected answer / rule:** Either a string path to a cache directory or a `joblib.Memory` object.
**Required facts (soft check):** `joblib.Memory`, `directory`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0011]** (`compose.rst` > Caching transformers: avoid repeated computation)
> Section: Caching transformers: avoid repeated computation
> 
> The parameter `memory` is needed in order to cache the transformers.
> `memory` can be either a string containing the directory where to cache the
> transformers or a `joblib.Memory <https://joblib.readthedocs.io/en/latest/user_guide/memory.html>`_
> object::
> 
>     >>> from tempfile import mkdtemp
>     >>> from shutil import rmtree
>     >>> from sklearn.decomposition import PCA
>     >>> from sklearn.svm import SVC
>     >>> from sklearn.pipeline import Pipeline
>     >>> estimators = [('reduce_dim', PCA()), ('clf', SVC())]
>     >>> cachedir = mkdtemp()
>     >>> pipe = Pipeline(estimators, memory=cachedir)
>     >>> pipe
>     Pipeline(memory=...,
>              steps=[('reduce_dim', PCA()), ('clf', SVC())])
>     >>> # Clear the cache directory when you don't need it anymore
>     >>> rmtree(cachedir)
> 
> .. dropdown:: Side effect of caching transformers
>   :color: warning
>

- [ ] Approved   |   Edit needed:

---

### q026 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** My regression target y is heavily skewed. Which wrapper lets me transform y before fitting and automatically inverse-transform predictions?
**Expected answer / rule:** `sklearn.compose.TransformedTargetRegressor`, which takes the `regressor` and the `transformer` applied to `y`.
**Required facts (soft check):** `TransformedTargetRegressor`, `inverse transform`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0013]** (`compose.rst` > Transforming target in regression)
> Section: Transforming target in regression
> 
> sklearn.compose.TransformedTargetRegressor transforms the
> targets `y` before fitting a regression model. The predictions are mapped
> back to the original space via an inverse transform. It takes as an argument
> the regressor that will be used for prediction, and the transformer that will
> be applied to the target variable::
> 
>   >>> import numpy as np
>   >>> from sklearn.datasets import make_regression
>   >>> from sklearn.compose import TransformedTargetRegressor
>   >>> from sklearn.preprocessing import QuantileTransformer
>   >>> from sklearn.linear_model import LinearRegression
>   >>> from sklearn.model_selection import train_test_split
>   >>> # create a synthetic dataset
>   >>> X, y = make_regression(n_samples=20640,
>   ...                        n_features=8,
>   ...                        noise=100.0,
>   ...                        random_state=0)
>   >>> y = np.exp( 1 + (y - y.min()) * (4 / (y.max() - y.min())))
>   >>> X, y = X[:2000, :], y[:2000]  # select a subset of data
>   >>> transformer = QuantileTransformer(output_distribution='normal')
>   >>> regressor = LinearRegression()
>   >>> regr = TransformedTargetRegressor(regressor=regressor,
>   ...                                   transformer=transformer)
>   >>> X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
>   >>> regr.fit(X_train, y_train)
>   TransformedTargetRegressor(...)
>   >>> print(f"R2 score: {regr.score(X_test, y_test):.2f}")
>   R2 score: 0.67
>   >>> raw_target_regr = LinearRegression().fit(X_train, y_train)
>   >>> print(f"R2 score: {raw_target_regr.score(X_test, y_test):.2f}")
>   R2 score: 0.64
>

- [ ] Approved   |   Edit needed:

---

### q027 | `dev` | `answerable` (`two_chunk`, `hard`)
**Question:** How does FeatureUnion differ from ColumnTransformer when building feature engineering pipelines?
**Expected answer / rule:** `FeatureUnion` fits multiple transformers in parallel independently and concatenates their outputs side-by-side (it doesn't assign separate columns to each). `ColumnTransformer` applies different transformers to specific columns of an array, sparse matrix, or pandas DataFrame inside a leak-safe pipeline.
**Required facts (soft check):** `parallel`, `concatenated`, `different columns`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0017]** (`compose.rst` > FeatureUnion: composite feature spaces)
> Section: FeatureUnion: composite feature spaces
> 
> FeatureUnion combines several transformer objects into a new
> transformer that combines their output. A FeatureUnion takes
> a list of transformer objects. During fitting, each of these
> is fit to the data independently. The transformers are applied in parallel,
> and the feature matrices they output are concatenated side-by-side into a
> larger matrix.
> 
> When you want to apply different transformations to each field of the data,
> see the related class sklearn.compose.ColumnTransformer
> (see user guide).
> 
> FeatureUnion serves the same purposes as Pipeline -
> convenience and joint parameter estimation and validation.
> 
> FeatureUnion and Pipeline can be combined to
> create complex models.
> 
> (A FeatureUnion has no way of checking whether two transformers
> might produce identical features. It only produces a union when the
> feature sets are disjoint, and making sure they are is the caller's
> responsibility.)
>
> **[compose_0020]** (`compose.rst` > ColumnTransformer for heterogeneous data)
> Section: ColumnTransformer for heterogeneous data
> 
> The sklearn.compose.ColumnTransformer helps performing different
> transformations for different columns of the data, within a
> sklearn.pipeline.Pipeline that is safe from data leakage and that can
> be parametrized. sklearn.compose.ColumnTransformer works on
> arrays, sparse matrices, and
> `pandas DataFrames <https://pandas.pydata.org/pandas-docs/stable/>`__.
> 
> To each column, a different transformation can be applied, such as
> preprocessing or a specific feature extraction method::
> 
>   >>> import pandas as pd
>   >>> X = pd.DataFrame(
>   ...     {'city': ['London', 'London', 'Paris', 'Sallisaw'],
>   ...      'title': ["His Last Bow", "How Watson Learned the Trick",
>   ...                "A Moveable Feast", "The Grapes of Wrath"],
>   ...      'expert_rating': [5, 3, 4, 5],
>   ...      'user_rating': [4, 5, 4, 3]})
>

- [ ] Approved   |   Edit needed:

---

### q028 | `held_out` | `answerable` (`single_chunk`, `medium`)
**Question:** In ColumnTransformer, why should I pass 'title' as a string for CountVectorizer but ['city'] as a list for OneHotEncoder?
**Expected answer / rule:** `CountVectorizer` expects a 1D array input so the column is given as a string (`'title'`), while `OneHotEncoder` (like most transformers) expects 2D input so the column is given as a list of strings (`['city']`).
**Required facts (soft check):** `1D`, `2D`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0022]** (`compose.rst` > ColumnTransformer for heterogeneous data)
> Section: ColumnTransformer for heterogeneous data
> 
> In the above example, the
> sklearn.feature_extraction.text.CountVectorizer expects a 1D array as
> input and therefore the columns were specified as a string (`'title'`).
> However, sklearn.preprocessing.OneHotEncoder
> as most of other transformers expects 2D data, therefore in that case you need
> to specify the column as a list of strings (`['city']`).
>

- [ ] Approved   |   Edit needed:

---

### q029 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How do I tell ColumnTransformer to keep columns I didn't transform instead of dropping them?
**Expected answer / rule:** Pass `remainder='passthrough'` so the remaining columns are appended at the end of the transformed output.
**Required facts (soft check):** `remainder='passthrough'`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0024]** (`compose.rst` > ColumnTransformer for heterogeneous data)
> Section: ColumnTransformer for heterogeneous data
> 
> Strings can reference columns if the input is a DataFrame, integers are always
> interpreted as the positional columns.
> 
> We can keep the remaining rating columns by setting
> `remainder='passthrough'`. The values are appended to the end of the
> transformation::
> 
>   >>> column_trans = ColumnTransformer(
>   ...     [('city_category', OneHotEncoder(dtype='int'),['city']),
>   ...      ('title_bow', CountVectorizer(), 'title')],
>   ...     remainder='passthrough')
> 
>   >>> column_trans.fit_transform(X)
>   array([[1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 5, 4],
>          [1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 3, 5],
>          [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 4, 4],
>          [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 5, 3]]...)
>

- [ ] Approved   |   Edit needed:

---

### q030 | `held_out` | `answerable` (`two_chunk`, `hard`)
**Question:** I prefer preprocessing with pandas before train/test splitting because it's simpler. What two problems does the docs warn about, and which class solves both?
**Expected answer / rule:** Preprocessing before splitting risks data leakage (incorporating test statistics into CV scores) and stops you from jointly tuning preprocessor parameters. `ColumnTransformer` inside a `Pipeline` solves both.
**Required facts (soft check):** `data leakage`, `ColumnTransformer`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0019]** (`compose.rst` > ColumnTransformer for heterogeneous data)
> Section: ColumnTransformer for heterogeneous data
> 
> Many datasets contain features of different types, say text, floats, and dates,
> where each type of feature requires separate preprocessing or feature
> extraction steps.  Often it is easiest to preprocess data before applying
> scikit-learn methods, for example using `pandas <https://pandas.pydata.org/>`__.
> Processing your data before passing it to scikit-learn might be problematic for
> one of the following reasons:
> 
> 1. Incorporating statistics from test data into the preprocessors makes
>    cross-validation scores unreliable (known as *data leakage*),
>    for example in the case of scalers or imputing missing values.
> 2. You may want to include the parameters of the preprocessors in a
>    parameter search.
> 
> The sklearn.compose.ColumnTransformer helps performing different
> transformations for different columns of the data, within a
> sklearn.pipeline.Pipeline that is safe from data leakage and that can
> be parametrized. sklearn.compose.ColumnTransformer works on
> arrays, sparse matrices, and
> `pandas DataFrames <https://pandas.pydata.org/pandas-docs/stable/>`__.
>
> **[compose_0020]** (`compose.rst` > ColumnTransformer for heterogeneous data)
> Section: ColumnTransformer for heterogeneous data
> 
> The sklearn.compose.ColumnTransformer helps performing different
> transformations for different columns of the data, within a
> sklearn.pipeline.Pipeline that is safe from data leakage and that can
> be parametrized. sklearn.compose.ColumnTransformer works on
> arrays, sparse matrices, and
> `pandas DataFrames <https://pandas.pydata.org/pandas-docs/stable/>`__.
> 
> To each column, a different transformation can be applied, such as
> preprocessing or a specific feature extraction method::
> 
>   >>> import pandas as pd
>   >>> X = pd.DataFrame(
>   ...     {'city': ['London', 'London', 'Paris', 'Sallisaw'],
>   ...      'title': ["His Last Bow", "How Watson Learned the Trick",
>   ...                "A Moveable Feast", "The Grapes of Wrath"],
>   ...      'expert_rating': [5, 3, 4, 5],
>   ...      'user_rating': [4, 5, 4, 3]})
>

- [ ] Approved   |   Edit needed:

---

### q031 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How can I turn off the HTML diagram view for a Pipeline in Jupyter and switch back to plain text?
**Expected answer / rule:** Call `sklearn.set_config(display='text')`.
**Required facts (soft check):** `set_config`, `text`
**Expected refusal:** `False`

**Source chunk text:**
> **[compose_0028]** (`compose.rst` > Visualizing Composite Estimators)
> Section: Visualizing Composite Estimators
> 
> Estimators are displayed with an HTML representation when shown in a
> jupyter notebook. This is useful to diagnose or visualize a Pipeline with
> many estimators. This visualization is activated by default::
> 
>   >>> column_trans  # doctest: +SKIP
> 
> It can be deactivated by setting the `display` option in sklearn.set_config
> to 'text'::
> 
>   >>> from sklearn import set_config
>   >>> set_config(display='text')  # doctest: +SKIP
>   >>> # displays text representation in a jupyter context
>   >>> column_trans  # doctest: +SKIP
> 
> An example of the HTML output can be seen in the
> **HTML representation of Pipeline** section of
> sphx_glr_auto_examples_compose_plot_column_transformer_mixed_types.py.
> As an alternative, the HTML can be written to a file using
> sklearn.utils.estimator_html_repr::
> 
>    >>> from sklearn.utils import estimator_html_repr
>    >>> with open('my_estimator.html', 'w') as f:  # doctest: +SKIP
>    ...     f.write(estimator_html_repr(clf))
> 
> * sphx_glr_auto_examples_compose_plot_column_transformer.py
> * sphx_glr_auto_examples_compose_plot_column_transformer_mixed_types.py
>

- [ ] Approved   |   Edit needed:

---

### q032 | `held_out` | `answerable` (`two_chunk`, `medium`)
**Question:** If I want to standardize features and fit LogisticRegression without leaking test statistics, how do I wire them together?
**Expected answer / rule:** Put `StandardScaler()` and `LogisticRegression()` into a pipeline via `make_pipeline(StandardScaler(), LogisticRegression())` and call `pipe.fit(X_train, y_train)`. `Pipeline` ensures the scaler learns mean and standard deviation only on the training samples.
**Required facts (soft check):** `make_pipeline`, `StandardScaler`, `X_train`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0004]** (`preprocessing.rst` > Standardization, or mean removal and variance scaling)
> Section: Standardization, or mean removal and variance scaling
> 
> ..    >>> print_options = np.set_printoptions(print_options)
> 
> This class implements the `Transformer` API to compute the mean and
> standard deviation on a training set so as to be able to later re-apply the
> same transformation on the testing set. This class is hence suitable for
> use in the early steps of a sklearn.pipeline.Pipeline::
> 
>   >>> from sklearn.datasets import make_classification
>   >>> from sklearn.linear_model import LogisticRegression
>   >>> from sklearn.model_selection import train_test_split
>   >>> from sklearn.pipeline import make_pipeline
>   >>> from sklearn.preprocessing import StandardScaler
> 
>   >>> X, y = make_classification(random_state=42)
>   >>> X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
>   >>> pipe = make_pipeline(StandardScaler(), LogisticRegression())
>   >>> pipe.fit(X_train, y_train)  # apply scaling on training data
>   Pipeline(steps=[('standardscaler', StandardScaler()),
>                   ('logisticregression', LogisticRegression())])
> 
>   >>> pipe.score(X_test, y_test)  # apply scaling on testing data, without leaking training data.
>   0.96
>
> **[compose_0002]** (`compose.rst` > Pipeline: chaining estimators)
> Section: Pipeline: chaining estimators
> 
> Pipeline can be used to chain multiple estimators
> into one. This is useful as there is often a fixed sequence
> of steps in processing the data, for example feature selection, normalization
> and classification. Pipeline serves multiple purposes here:
> 
> Convenience and encapsulation
>     You only have to call fit and predict once on your
>     data to fit a whole sequence of estimators.
> Joint parameter selection
>     You can grid search
>     over parameters of all estimators in the pipeline at once.
> Safety
>     Pipelines help avoid leaking statistics from your test data into the
>     trained model in cross-validation, by ensuring that the same samples are
>     used to train the transformers and predictors.
> 
> All estimators in a pipeline, except the last one, must be transformers
> (i.e. must have a transform method).
> The last estimator may be any type (transformer, classifier, etc.).
>

- [ ] Approved   |   Edit needed:

---

### q033 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** Why is evaluating a model on the exact same data used to train it considered a mistake?
**Expected answer / rule:** A model that simply memorizes training labels gets a perfect score there but fails to generalize to unseen data—this is called overfitting. Hold out a test set (`X_test, y_test`) instead.
**Required facts (soft check):** `overfitting`, `test set`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0001]** (`cross_validation.rst` > Cross-validation: evaluating estimator performance)
> Section: Cross-validation: evaluating estimator performance
> 
> Learning the parameters of a prediction function and testing it on the
> same data is a methodological mistake: a model that would just repeat
> the labels of the samples that it has just seen would have a perfect
> score but would fail to predict anything useful on yet-unseen data.
> This situation is called **overfitting**.
> To avoid it, it is common practice when performing
> a (supervised) machine learning experiment
> to hold out part of the available data as a **test set** `X_test, y_test`.
> Note that the word "experiment" is not intended
> to denote academic use only,
> because even in commercial settings
> machine learning usually starts out experimentally.
> Here is a flowchart of typical cross validation workflow in model training.
> The best parameters can be determined by
> grid search techniques.
>

- [ ] Approved   |   Edit needed:

---

### q034 | `dev` | `answerable` (`two_chunk`, `medium`)
**Question:** What can cross_validate return that cross_val_score cannot?
**Expected answer / rule:** `cross_validate` supports specifying multiple evaluation metrics and returns a dict with `fit_time`, `score_time`, and `test_score` (or `test_<scorer>`), plus optionally training scores (`return_train_score=True`), fitted estimators, and split indices.
**Required facts (soft check):** `multiple metrics`, `fit_time`, `score_time`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0006]** (`cross_validation.rst` > Computing cross-validated metrics)
> Section: Computing cross-validated metrics
> 
> The simplest way to use cross-validation is to call the
> cross_val_score helper function on the estimator and the dataset.
> 
> The following example demonstrates how to estimate the accuracy of a linear
> kernel support vector machine on the iris dataset by splitting the data, fitting
> a model and computing the score 5 consecutive times (with different splits each
> time)::
> 
>   >>> from sklearn.model_selection import cross_val_score
>   >>> clf = svm.SVC(kernel='linear', C=1, random_state=42)
>   >>> scores = cross_val_score(clf, X, y, cv=5)
>   >>> scores
>   array([0.96, 1. , 0.96, 0.96, 1. ])
> 
> The mean score and the standard deviation are hence given by::
> 
>   >>> print("%0.2f accuracy with a standard deviation of %0.2f" % (scores.mean(), scores.std()))
>   0.98 accuracy with a standard deviation of 0.02
> 
> By default, the score computed at each CV iteration is the `score`
> method of the estimator. It is possible to change this by using the
> scoring parameter::
> 
>   >>> from sklearn import metrics
>   >>> scores = cross_val_score(
>   ...     clf, X, y, cv=5, scoring='f1_macro')
>   >>> scores
>   array([0.96, 1., 0.96, 0.96, 1.])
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

### q035 | `held_out` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Does cross_validate compute training-set scores by default so I can immediately spot overfitting?
**Expected answer / rule:** No. `return_train_score` defaults to `False` to save computation time; you must explicitly set `return_train_score=True` to get training scores.
**Required facts (soft check):** `False`, `return_train_score`, `True`
**Expected refusal:** `False`

**Source chunk text:**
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

### q036 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** What restriction applies to the cv splitter when using cross_val_predict?
**Expected answer / rule:** Only cross-validation strategies that assign every sample to a test set exactly once can be used; otherwise `cross_val_predict` raises an exception.
**Required facts (soft check):** `exactly once`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0013]** (`cross_validation.rst` > Obtaining predictions by cross-validation)
> Section: Obtaining predictions by cross-validation
> 
> The function cross_val_predict has a similar interface to
> cross_val_score, but returns, for each element in the input, the
> prediction that was obtained for that element when it was in the test set. Only
> cross-validation strategies that assign all elements to a test set exactly once
> can be used (otherwise, an exception is raised).
> 
> .. warning:: Note on inappropriate usage of cross_val_predict
> 
>     The result of cross_val_predict may be different from those
>     obtained using cross_val_score as the elements are grouped in
>     different ways. The function cross_val_score takes an average
>     over cross-validation folds, whereas cross_val_predict simply
>     returns the labels (or probabilities) from several distinct models
>     undistinguished. Thus, cross_val_predict is not an appropriate
>     measure of generalization error.
> 
> The function cross_val_predict is appropriate for:
>   - Visualization of predictions obtained from different models.
>   - Model blending: When predictions of one supervised estimator are used to
>     train another estimator in ensemble methods.
> 
> The available cross validation iterators are introduced in the following
> section.
>

- [ ] Approved   |   Edit needed:

---

### q037 | `dev` | `answerable` (`two_chunk`, `hard`)
**Question:** How does LeaveOneOut compare to KFold on compute cost and error-estimation variance?
**Expected answer / rule:** `LeaveOneOut` is equivalent to `KFold` with `k = n` samples. Because it trains `n` models on `n - 1` samples (instead of `k` models on `(k-1)n/k`), it is usually more expensive than k-fold and often produces high variance as a test-error estimator.
**Required facts (soft check):** `n models`, `high variance`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0017]** (`cross_validation.rst` > K-fold)
> Section: K-fold
> 
> KFold divides all the samples in k groups of samples,
> called folds (if k = n, this is equivalent to the *Leave One
> Out* strategy), of equal sizes (if possible). The prediction function is
> learned using k - 1 folds, and the fold left out is used for test.
> 
> Example of 2-fold cross-validation on a dataset with 4 samples::
> 
>   >>> import numpy as np
>   >>> from sklearn.model_selection import KFold
> 
>   >>> X = ["a", "b", "c", "d"]
>   >>> kf = KFold(n_splits=2)
>   >>> for train, test in kf.split(X):
>   ...     print("%s %s" % (train, test))
>   [2 3] [0 1]
>   [0 1] [2 3]
> 
> Here is a visualization of the cross-validation behavior. Note that
> KFold is not affected by classes or groups.
> 
> Each fold is constituted by two arrays: the first one is related to the
> *training set*, and the second one to the *test set*.
> Thus, one can create the training/test sets using numpy indexing::
> 
>   >>> X = np.array([[0., 0.], [1., 1.], [-1., -1.], [2., 2.]])
>   >>> y = np.array([0, 1, 0, 1])
>   >>> X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]
>
> **[cross_validation_0020]** (`cross_validation.rst` > Leave One Out (LOO))
> Section: Leave One Out (LOO)
> 
> Potential users of LOO for model selection should weigh a few known caveats.
> When compared with k-fold cross validation, one builds n models
> from n samples instead of k models, where n > k.
> Moreover, each is trained on n - 1 samples rather than
> (k-1) n / k. In both ways, assuming k is not too large
> and k < n, LOO is more computationally expensive than k-fold
> cross validation.
> 
> In terms of accuracy, LOO often results in high variance as an estimator for the
> test error. Intuitively, since n - 1 of
> the n samples are used to build each model, models constructed from
> folds are virtually identical to each other and to the model built from the
> entire training set.
> 
> However, if the learning curve is steep for the training size in question,
> then 5 or 10-fold cross validation can overestimate the generalization error.
> 
> As a general rule, most authors and empirical evidence suggest that 5 or 10-fold
> cross validation should be preferred to LOO.
> 
> .. dropdown:: References
>

- [ ] Approved   |   Edit needed:

---

### q038 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** In LeavePOut with p > 1, are the test folds disjoint like KFold?
**Expected answer / rule:** No. `LeavePOut` produces `C(n, p)` train-test pairs by removing `p` samples, and unlike `LeaveOneOut` and `KFold`, the test sets overlap when `p > 1`.
**Required facts (soft check):** `overlap`, `p > 1`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0022]** (`cross_validation.rst` > Leave P Out (LPO))
> Section: Leave P Out (LPO)
> 
> LeavePOut is very similar to LeaveOneOut as it creates all
> the possible training/test sets by removing p samples from the complete
> set. For n samples, this produces {n \choose p} train-test
> pairs. Unlike LeaveOneOut and KFold, the test sets will
> overlap for p > 1.
> 
> Example of Leave-2-Out on a dataset with 4 samples::
> 
>   >>> from sklearn.model_selection import LeavePOut
> 
>   >>> X = np.ones(4)
>   >>> lpo = LeavePOut(p=2)
>   >>> for train, test in lpo.split(X):
>   ...     print("%s %s" % (train, test))
>   [2 3] [0 1]
>   [1 3] [0 2]
>   [1 2] [0 3]
>   [0 3] [1 2]
>   [0 2] [1 3]
>   [0 1] [2 3]
>

- [ ] Approved   |   Edit needed:

---

### q039 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How do I make ShuffleSplit produce the exact same train/test splits every time I run my script?
**Expected answer / rule:** Pass a fixed seed to the `random_state` parameter.
**Required facts (soft check):** `random_state`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0023]** (`cross_validation.rst` > Random permutations cross-validation a.k.a. Shuffle & Split)
> Section: Random permutations cross-validation a.k.a. Shuffle & Split
> 
> The ShuffleSplit iterator will generate a user defined number of
> independent train / test dataset splits. Samples are first shuffled and
> then split into a pair of train and test sets.
> 
> It is possible to control the randomness for reproducibility of the
> results by explicitly seeding the `random_state` pseudo random number
> generator.
> 
> Here is a usage example::
> 
>   >>> from sklearn.model_selection import ShuffleSplit
>   >>> X = np.arange(10)
>   >>> ss = ShuffleSplit(n_splits=5, test_size=0.25, random_state=0)
>   >>> for train_index, test_index in ss.split(X):
>   ...     print("%s %s" % (train_index, test_index))
>   [9 1 6 7 3 0 5] [2 8 4]
>   [2 9 8 0 6 7 4] [3 5 1]
>   [4 5 1 0 6 9 7] [2 3 8]
>   [2 7 5 8 0 3 4] [6 1 9]
>   [4 1 0 6 8 9 3] [5 2 7]
> 
> Here is a visualization of the cross-validation behavior. Note that
> ShuffleSplit is not affected by classes or groups.
> 
> ShuffleSplit is thus a good alternative to KFold cross
> validation that allows a finer control on the number of iterations and
> the proportion of samples on each side of the train / test split.
>

- [ ] Approved   |   Edit needed:

---

### q040 | `held_out` | `answerable` (`two_chunk`, `medium`)
**Question:** Why should I choose StratifiedKFold instead of plain KFold on an imbalanced classification dataset?
**Expected answer / rule:** `StratifiedKFold` preserves roughly the same percentage of samples from each target class in every fold, whereas plain `KFold` does not guarantee balanced class proportions across folds.
**Required facts (soft check):** `percentage`, `class`
**Expected refusal:** `False`

**Source chunk text:**
> **[cross_validation_0017]** (`cross_validation.rst` > K-fold)
> Section: K-fold
> 
> KFold divides all the samples in k groups of samples,
> called folds (if k = n, this is equivalent to the *Leave One
> Out* strategy), of equal sizes (if possible). The prediction function is
> learned using k - 1 folds, and the fold left out is used for test.
> 
> Example of 2-fold cross-validation on a dataset with 4 samples::
> 
>   >>> import numpy as np
>   >>> from sklearn.model_selection import KFold
> 
>   >>> X = ["a", "b", "c", "d"]
>   >>> kf = KFold(n_splits=2)
>   >>> for train, test in kf.split(X):
>   ...     print("%s %s" % (train, test))
>   [2 3] [0 1]
>   [0 1] [2 3]
> 
> Here is a visualization of the cross-validation behavior. Note that
> KFold is not affected by classes or groups.
> 
> Each fold is constituted by two arrays: the first one is related to the
> *training set*, and the second one to the *test set*.
> Thus, one can create the training/test sets using numpy indexing::
> 
>   >>> X = np.array([[0., 0.], [1., 1.], [-1., -1.], [2., 2.]])
>   >>> y = np.array([0, 1, 0, 1])
>   >>> X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]
>
> **[cross_validation_0026]** (`cross_validation.rst` > Stratified K-fold)
> Section: Stratified K-fold
> 
> StratifiedKFold is a variation of *K-fold* which returns *stratified*
> folds: each set contains approximately the same percentage of samples of each
> target class as the complete set.
> 
> Here is an example of stratified 3-fold cross-validation on a dataset with 50 samples from
> two unbalanced classes.  We show the number of samples in each class and compare with
> KFold.
> 
>   >>> from sklearn.model_selection import StratifiedKFold, KFold
>   >>> import numpy as np
>   >>> X, y = np.ones((50, 1)), np.hstack(([0] * 45, [1] * 5))
>   >>> skf = StratifiedKFold(n_splits=3)
>   >>> for train, test in skf.split(X, y):
>   ...     print('train -  {}   |   test -  {}'.format(
>   ...         np.bincount(y[train]), np.bincount(y[test])))
>   train -  [30  3]   |   test -  [15  2]
>   train -  [30  3]   |   test -  [15  2]
>   train -  [30  4]   |   test -  [15  1]
>   >>> kf = KFold(n_splits=3)
>   >>> for train, test in kf.split(X, y):
>   ...     print('train -  {}   |   test -  {}'.format(
>   ...         np.bincount(y[train]), np.bincount(y[test])))
>   train -  [28  5]   |   test -  [17]
>   train -  [28  5]   |   test -  [17]
>   train -  [34]   |   test -  [11  5]
>

- [ ] Approved   |   Edit needed:
