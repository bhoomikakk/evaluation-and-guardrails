# Test Set Review — Batch 1 of 5 (`q001`–`q020`)

Review each case below against the quoted source chunk text. Tell me any IDs to edit or confirm `Batch X approved`.
*(Do not worry about `held_out` leaking — reviewing labels is fine; just don't tune prompts or thresholds on `held_out`.)*

---

### q001 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** Why do models like SVMs with RBF kernels care about feature scaling?
**Expected answer / rule:** Objective functions such as the RBF kernel in SVMs or l1/l2 regularizers assume features are centered near zero and have variance of similar magnitude; a feature with much larger variance can dominate the objective.
**Required facts (soft check):** `variance`, `zero`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0002]** (`preprocessing.rst` > Standardization, or mean removal and variance scaling)
> Section: Standardization, or mean removal and variance scaling
> 
> **Standardization** of datasets is a **common requirement for many
> machine learning estimators** implemented in scikit-learn; they might behave
> badly if the individual features do not more or less look like standard
> normally distributed data: Gaussian with **zero mean and unit variance**.
> 
> In practice we often ignore the shape of the distribution and just
> transform the data to center it by removing the mean value of each
> feature, then scale it by dividing non-constant features by their
> standard deviation.
> 
> For instance, many elements used in the objective function of
> a learning algorithm (such as the RBF kernel of Support Vector
> Machines or the l1 and l2 regularizers of linear models) may assume that
> all features are centered around zero or have variance in the same
> order. If a feature has a variance that is orders of magnitude larger
> than others, it might dominate the objective function and make the
> estimator unable to learn from other features correctly as expected.
>

- [ ] Approved   |   Edit needed:

---

### q002 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How can I make StandardScaler only divide by standard deviation without subtracting the mean?
**Expected answer / rule:** Pass `with_mean=False` to the `StandardScaler` constructor (and `with_std=False` disables scaling).
**Required facts (soft check):** `with_mean=False`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0005]** (`preprocessing.rst` > Standardization, or mean removal and variance scaling)
> Section: Standardization, or mean removal and variance scaling
> 
> It is possible to disable either centering or scaling by either
> passing `with_mean=False` or `with_std=False` to the constructor
> of StandardScaler.
>

- [ ] Approved   |   Edit needed:

---

### q003 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** When would I pick MinMaxScaler or MaxAbsScaler over StandardScaler?
**Expected answer / rule:** They are useful when you want robustness to very small feature standard deviations and when preserving zero entries in sparse data.
**Required facts (soft check):** `sparse`, `zero`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0006]** (`preprocessing.rst` > Scaling features to a range)
> Section: Scaling features to a range
> 
> An alternative standardization is scaling features to
> lie between a given minimum and maximum value, often between zero and one,
> or so that the maximum absolute value of each feature is scaled to unit size.
> This can be achieved using MinMaxScaler or MaxAbsScaler,
> respectively.
> 
> The motivation to use this scaling includes robustness to very small
> standard deviations of features and preserving zero entries in sparse data.
> 
> Here is an example to scale a toy data matrix to the `[0, 1]` range::
> 
>   >>> X_train = np.array([[ 1., -1.,  2.],
>   ...                     [ 2.,  0.,  0.],
>   ...                     [ 0.,  1., -1.]])
>   ...
>   >>> min_max_scaler = preprocessing.MinMaxScaler()
>   >>> X_train_minmax = min_max_scaler.fit_transform(X_train)
>   >>> X_train_minmax
>   array([[0.5       , 0.        , 1.        ],
>          [1.        , 0.5       , 0.33333333],
>          [0.        , 1.        , 0.        ]])
>

- [ ] Approved   |   Edit needed:

---

### q004 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** What scaler should I reach for if my matrix is mostly zeros (scipy.sparse)?
**Expected answer / rule:** Use `MaxAbsScaler` as the recommended option for sparse data because centering destroys sparseness. `StandardScaler` also accepts `scipy.sparse` matrices if you explicitly pass `with_mean=False`, otherwise it raises a `ValueError`.
**Required facts (soft check):** `MaxAbsScaler`, `with_mean=False`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0009]** (`preprocessing.rst` > Scaling sparse data)
> Section: Scaling sparse data
> 
> Centering sparse data would destroy the sparseness structure in the data, and
> thus rarely is a sensible thing to do. However, it can make sense to scale
> sparse inputs, especially if features are on different scales.
> 
> MaxAbsScaler was specifically designed for scaling
> sparse data, and is the recommended way to go about this.
> However, StandardScaler can accept `scipy.sparse`
> matrices  as input, as long as `with_mean=False` is explicitly passed
> to the constructor. Otherwise a `ValueError` will be raised as
> silently centering would break the sparsity and would often crash the
> execution by allocating excessive amounts of memory unintentionally.
> RobustScaler cannot be fitted to sparse inputs, but you can use
> the `transform` method on sparse inputs.
> 
> Note that the scalers accept both Compressed Sparse Rows and Compressed
> Sparse Columns format (see `scipy.sparse.csr_matrix` and
> `scipy.sparse.csc_matrix`). Any other sparse input will be **converted to
> the Compressed Sparse Rows representation**.  To avoid unnecessary memory
> copies, it is recommended to choose the CSR or CSC representation upstream.
>

- [ ] Approved   |   Edit needed:

---

### q005 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** My tabular data has extreme outliers and StandardScaler is getting thrown off. What should I swap in?
**Expected answer / rule:** Use `RobustScaler` as a drop-in replacement because it uses more robust estimates for the center and range instead of mean and variance.
**Required facts (soft check):** `RobustScaler`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0011]** (`preprocessing.rst` > Scaling data with outliers)
> Section: Scaling data with outliers
> 
> If your data contains many outliers, scaling using the mean and variance
> of the data is likely to not work very well. In these cases, you can use
> RobustScaler as a drop-in replacement instead. It uses
> more robust estimates for the center and range of your data.
> 
> .. dropdown:: References
> 
>   Further discussion on the importance of centering and scaling data is
>   available on this FAQ: `Should I normalize/standardize/rescale the data?
>   <http://www.faqs.org/faqs/ai-faq/neural-nets/part2/section-16.html>`_
> 
> .. dropdown:: Scaling vs Whitening
> 
>   It is sometimes not enough to center and scale the features
>   independently, since a downstream model can further make some assumption
>   on the linear independence of the features.
> 
>   To address this issue you can use sklearn.decomposition.PCA with
>   `whiten=True` to further remove the linear correlation across features.
>

- [ ] Approved   |   Edit needed:

---

### q006 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** Which transformer maps data to a uniform distribution between 0 and 1 without assuming a parametric form?
**Expected answer / rule:** `QuantileTransformer` provides a non-parametric transformation that maps features to a uniform distribution between 0 and 1.
**Required facts (soft check):** `QuantileTransformer`, `uniform`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0016]** (`preprocessing.rst` > Mapping to a Uniform distribution)
> Section: Mapping to a Uniform distribution
> 
> QuantileTransformer provides a non-parametric
> transformation to map the data to a uniform distribution
> with values between 0 and 1::
> 
>   >>> from sklearn.datasets import load_iris
>   >>> from sklearn.model_selection import train_test_split
>   >>> X, y = load_iris(return_X_y=True)
>   >>> X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
>   >>> quantile_transformer = preprocessing.QuantileTransformer(random_state=0)
>   >>> X_train_trans = quantile_transformer.fit_transform(X_train)
>   >>> X_test_trans = quantile_transformer.transform(X_test)
>   >>> np.percentile(X_train[:, 0], [0, 25, 50, 75, 100]) # doctest: +SKIP
>   array([ 4.3,  5.1,  5.8,  6.5,  7.9])
> 
> This feature corresponds to the sepal length in cm. Once the quantile
> transformation is applied, those landmarks approach closely the percentiles
> previously defined::
> 
>   >>> np.percentile(X_train_trans[:, 0], [0, 25, 50, 75, 100])
>   ... # doctest: +SKIP
>   array([ 0.00 ,  0.24,  0.49,  0.73,  0.99 ])
>

- [ ] Approved   |   Edit needed:

---

### q007 | `held_out` | `answerable` (`single_chunk`, `medium`)
**Question:** Which two power transforms does PowerTransformer support for making skewed features look more Gaussian?
**Expected answer / rule:** `PowerTransformer` provides the Yeo-Johnson transform and the Box-Cox transform.
**Required facts (soft check):** `Yeo-Johnson`, `Box-Cox`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0018]** (`preprocessing.rst` > Mapping to a Gaussian distribution)
> Section: Mapping to a Gaussian distribution
> 
> In many modeling scenarios, normality of the features in a dataset is desirable.
> Power transforms are a family of parametric, monotonic transformations that aim
> to map data from any distribution to as close to a Gaussian distribution as
> possible in order to stabilize variance and minimize skewness.
> 
> PowerTransformer currently provides two such power transformations,
> the Yeo-Johnson transform and the Box-Cox transform.
> 
> .. dropdown:: Yeo-Johnson transform
> 
>   .. math::
>       x_i^{(\lambda)} =
>       \begin{cases}
>       [(x_i + 1)^\lambda - 1] / \lambda & \text{if } \lambda \neq 0, x_i \geq 0, \\[8pt]
>       \ln{(x_i + 1)} & \text{if } \lambda = 0, x_i \geq 0 \\[8pt]
>       -[(-x_i + 1)^{2 - \lambda} - 1] / (2 - \lambda) & \text{if } \lambda \neq 2, x_i < 0, \\[8pt]
>       - \ln (- x_i + 1) & \text{if } \lambda = 2, x_i < 0
>       \end{cases}
> 
> .. dropdown:: Box-Cox transform
> 
>   .. math::
>       x_i^{(\lambda)} =
>       \begin{cases}
>       \dfrac{x_i^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0, \\[8pt]
>       \ln{(x_i)} & \text{if } \lambda = 0,
>       \end{cases}
>

- [ ] Approved   |   Edit needed:

---

### q008 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** How is normalization with Normalizer different from scaling features column-wise?
**Expected answer / rule:** Normalization scales individual samples (rows) to have unit norm, whereas feature scalers transform features. `Normalizer` is stateless, so its `fit` method does nothing because each sample is treated independently.
**Required facts (soft check):** `samples`, `unit norm`, `fit`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0021]** (`preprocessing.rst` > Normalization)
> Section: Normalization
> 
> **Normalization** is the process of **scaling individual samples to have
> unit norm**. This process can be useful if you plan to use a quadratic form
> such as the dot-product or any other kernel to quantify the similarity
> of any pair of samples.
> 
> This assumption is the base of the `Vector Space Model
> <https://en.wikipedia.org/wiki/Vector_Space_Model>`_ often used in text
> classification and clustering contexts.
> 
> The function normalize provides a quick and easy way to perform this
> operation on a single array-like dataset, either using the `l1`, `l2`, or
> `max` norms::
> 
>   >>> X = [[ 1., -1.,  2.],
>   ...      [ 2.,  0.,  0.],
>   ...      [ 0.,  1., -1.]]
>   >>> X_normalized = preprocessing.normalize(X, norm='l2')
> 
>   >>> X_normalized
>   array([[ 0.408, -0.408,  0.812],
>          [ 1.   ,  0.   ,  0.   ],
>          [ 0.   ,  0.707, -0.707]])
> 
> The `preprocessing` module further provides a utility class
> Normalizer that implements the same operation using the
> `Transformer` API (even though the `fit` method is useless in this case:
> the class is stateless as this operation treats samples independently).
>
> **[preprocessing_0022]** (`preprocessing.rst` > Normalization)
> Section: Normalization
> 
> The `preprocessing` module further provides a utility class
> Normalizer that implements the same operation using the
> `Transformer` API (even though the `fit` method is useless in this case:
> the class is stateless as this operation treats samples independently).
> 
> This class is hence suitable for use in the early steps of a
> sklearn.pipeline.Pipeline::
> 
>   >>> normalizer = preprocessing.Normalizer().fit(X)  # fit does nothing
>   >>> normalizer
>   Normalizer()
> 
> The normalizer instance can then be used on sample vectors as any transformer::
> 
>   >>> normalizer.transform(X)
>   array([[ 0.408, -0.408,  0.812],
>          [ 1.   ,  0.   ,  0.   ],
>          [ 0.   ,  0.707, -0.707]])
> 
>   >>> normalizer.transform([[-1.,  1., 0.]])
>   array([[-0.707,  0.707,  0.]])
> 
> Note: L2 normalization is also known as spatial sign preprocessing.
> 
> .. dropdown:: Sparse input
> 
>   normalize and Normalizer accept **both dense array-like
>   and sparse matrices from scipy.sparse as input**.
>

- [ ] Approved   |   Edit needed:

---

### q009 | `held_out` | `answerable` (`single_chunk`, `medium`)
**Question:** What sparse matrix format should I convert to before calling normalize to avoid extra memory copies?
**Expected answer / rule:** Use Compressed Sparse Rows (`scipy.sparse.csr_matrix`), since sparse inputs are converted to CSR internally before Cython routines run.
**Required facts (soft check):** `CSR`, `csr_matrix`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0023]** (`preprocessing.rst` > Normalization)
> Section: Normalization
> 
> normalize and Normalizer accept **both dense array-like
>   and sparse matrices from scipy.sparse as input**.
> 
>   For sparse input the data is **converted to the Compressed Sparse Rows
>   representation** (see `scipy.sparse.csr_matrix`) before being fed to
>   efficient Cython routines. To avoid unnecessary memory copies, it is
>   recommended to choose the CSR representation upstream.
>

- [ ] Approved   |   Edit needed:

---

### q010 | `dev` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Since OrdinalEncoder turns categories into integers, it's safe to feed its output straight into any linear model as-is, right?
**Expected answer / rule:** No. Many scikit-learn estimators expect continuous input and will treat integer-encoded categories as ordered, which is often undesirable when categories have no natural order.
**Required facts (soft check):** `ordered`, `continuous`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0025]** (`preprocessing.rst` > Encoding categorical features)
> Section: Encoding categorical features
> 
> Such integer representation can, however, not be used directly with all
> scikit-learn estimators, as these expect continuous input, and would interpret
> the categories as being ordered, which is often not desired (i.e. the set of
> browsers was ordered arbitrarily).
> 
> By default, OrdinalEncoder will also passthrough missing values that
> are indicated by `np.nan`.
> 
>     >>> enc = preprocessing.OrdinalEncoder()
>     >>> X = [['male'], ['female'], [np.nan], ['female']]
>     >>> enc.fit_transform(X)
>     array([[ 1.],
>            [ 0.],
>            [nan],
>            [ 0.]])
> 
> OrdinalEncoder provides a parameter `encoded_missing_value` to encode
> the missing values without the need to create a pipeline and using
> sklearn.impute.SimpleImputer.
> 
>     >>> enc = preprocessing.OrdinalEncoder(encoded_missing_value=-1)
>     >>> X = [['male'], ['female'], [np.nan], ['female']]
>     >>> enc.fit_transform(X)
>     array([[ 1.],
>            [ 0.],
>            [-1.],
>            [ 0.]])
>

- [ ] Approved   |   Edit needed:

---

### q011 | `held_out` | `answerable` (`false_premise_correction`, `hard`)
**Question:** Doesn't OrdinalEncoder crash by default when a column contains np.nan values?
**Expected answer / rule:** No. By default, `OrdinalEncoder` passes through missing values indicated by `np.nan` without crashing.
**Required facts (soft check):** `passthrough`, `np.nan`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0025]** (`preprocessing.rst` > Encoding categorical features)
> Section: Encoding categorical features
> 
> Such integer representation can, however, not be used directly with all
> scikit-learn estimators, as these expect continuous input, and would interpret
> the categories as being ordered, which is often not desired (i.e. the set of
> browsers was ordered arbitrarily).
> 
> By default, OrdinalEncoder will also passthrough missing values that
> are indicated by `np.nan`.
> 
>     >>> enc = preprocessing.OrdinalEncoder()
>     >>> X = [['male'], ['female'], [np.nan], ['female']]
>     >>> enc.fit_transform(X)
>     array([[ 1.],
>            [ 0.],
>            [nan],
>            [ 0.]])
> 
> OrdinalEncoder provides a parameter `encoded_missing_value` to encode
> the missing values without the need to create a pipeline and using
> sklearn.impute.SimpleImputer.
> 
>     >>> enc = preprocessing.OrdinalEncoder(encoded_missing_value=-1)
>     >>> X = [['male'], ['female'], [np.nan], ['female']]
>     >>> enc.fit_transform(X)
>     array([[ 1.],
>            [ 0.],
>            [-1.],
>            [ 0.]])
>

- [ ] Approved   |   Edit needed:

---

### q012 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** If I set drop and handle_unknown='ignore' in OneHotEncoder, how are unseen categories encoded at transform time?
**Expected answer / rule:** Unknown categories are encoded as all zeros when both `handle_unknown='ignore'` and `drop` is not `None`.
**Required facts (soft check):** `all zeros`, `handle_unknown='ignore'`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0032]** (`preprocessing.rst` > Encoding categorical features)
> Section: Encoding categorical features
> 
> In the transformed `X`, the first column is the encoding of the feature with
> categories "male"/"female", while the remaining 6 columns are the encoding of
> the 2 features with respectively 3 categories each.
> 
> When `handle_unknown='ignore'` and `drop` is not None, unknown categories will
> be encoded as all zeros::
> 
>     >>> drop_enc = preprocessing.OneHotEncoder(drop='first',
>     ...                                        handle_unknown='ignore').fit(X)
>     >>> X_test = [['unknown', 'America', 'IE']]
>     >>> drop_enc.transform(X_test).toarray()
>     array([[0., 0., 0., 0., 0.]])
>

- [ ] Approved   |   Edit needed:

---

### q013 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** How can I collapse rare categories together in OneHotEncoder or OrdinalEncoder?
**Expected answer / rule:** Use the `min_frequency` and `max_categories` parameters. `min_frequency` can be an integer >= 1 (cardinality threshold) or a float in `(0.0, 1.0)` (fraction threshold).
**Required facts (soft check):** `min_frequency`, `max_categories`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0035]** (`preprocessing.rst` > Infrequent categories)
> Section: Infrequent categories
> 
> OneHotEncoder and OrdinalEncoder support aggregating
> infrequent categories into a single output for each feature. The parameters to
> enable the gathering of infrequent categories are `min_frequency` and
> `max_categories`.
> 
> 1. `min_frequency` is either an  integer greater or equal to 1, or a float in
>    the interval `(0.0, 1.0)`. If `min_frequency` is an integer, categories with
>    a cardinality smaller than `min_frequency`  will be considered infrequent.
>    If `min_frequency` is a float, categories with a cardinality smaller than
>    this fraction of the total number of samples will be considered infrequent.
>    The default value is 1, which means every category is encoded separately.
> 
> 2. `max_categories` is either `None` or any integer greater than 1. This
>    parameter sets an upper limit to the number of output features for each
>    input feature. `max_categories` includes the feature that combines
>    infrequent categories.
>

- [ ] Approved   |   Edit needed:

---

### q014 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** Why is TargetEncoder helpful for columns like zip code compared to one-hot encoding?
**Expected answer / rule:** It encodes unordered categories using the conditional target mean, avoiding the large feature-space blow-up that one-hot encoding causes on high-cardinality features like zip codes or regions.
**Required facts (soft check):** `cardinality`, `target mean`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0041]** (`preprocessing.rst` > Target Encoder)
> Section: Target Encoder
> 
> The TargetEncoder uses the target mean conditioned on the categorical
> feature for encoding unordered categories, i.e. nominal categories [PAR]_
> [MIC]_. This encoding scheme is useful with categorical features with high
> cardinality, where one-hot encoding would inflate the feature space making it
> more expensive for a downstream model to process. A classical example of high
> cardinality categories are location based such as zip code or region.
> 
> .. dropdown:: Binary classification targets
> 
>   For the binary classification target, the target encoding is given by:
> 
>   .. math::
>       S_i = \lambda_i\frac{n_{iY}}{n_i} + (1 - \lambda_i)\frac{n_Y}{n}
> 
>   where S_i is the encoding for category i, n_{iY} is the
>   number of observations with Y=1 and category i, n_i is
>   the number of observations with category i, n_Y is the number of
>   observations with Y=1, n is the number of observations, and
>   \lambda_i is a shrinkage factor for category i. The shrinkage
>   factor is given by:
> 
>   .. math::
>       \lambda_i = \frac{n_i}{m + n_i}
>

- [ ] Approved   |   Edit needed:

---

### q015 | `held_out` | `answerable` (`single_chunk`, `medium`)
**Question:** What does KBinsDiscretizer output by default, and how does it turn continuous numbers into bins?
**Expected answer / rule:** By default, `KBinsDiscretizer` outputs a one-hot encoded sparse matrix (configurable via `encode`). It computes bin edges during `fit` and maps values into those intervals using strategies like `'uniform'` or `'quantile'`.
**Required facts (soft check):** `one-hot`, `sparse`, `encode`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0047]** (`preprocessing.rst` > K-bins discretization)
> Section: K-bins discretization
> 
> KBinsDiscretizer discretizes features into `k` bins::
> 
>   >>> X = np.array([[ -3., 5., 15 ],
>   ...               [  0., 6., 14 ],
>   ...               [  6., 3., 11 ]])
>   >>> est = preprocessing.KBinsDiscretizer(n_bins=[3, 2, 2], encode='ordinal').fit(X)
> 
> By default the output is one-hot encoded into a sparse matrix
> (See preprocessing_categorical_features)
> and this can be configured with the `encode` parameter.
> For each feature, the bin edges are computed during `fit` and together with
> the number of bins, they will define the intervals. Therefore, for the current
> example, these intervals are defined as:
> 
> - feature 1: {[-\infty, -1), [-1, 2), [2, \infty)}
> - feature 2: {[-\infty, 5), [5, \infty)}
> - feature 3: {[-\infty, 14), [14, \infty)}
> 
> Based on these bin intervals, `X` is transformed as follows::
> 
>   >>> est.transform(X)                      # doctest: +SKIP
>   array([[ 0., 1., 1.],
>          [ 1., 1., 1.],
>          [ 2., 0., 0.]])
> 
> The resulting dataset contains ordinal attributes which can be further used
> in a sklearn.pipeline.Pipeline.
>
> **[preprocessing_0048]** (`preprocessing.rst` > K-bins discretization)
> Section: K-bins discretization
> 
> The resulting dataset contains ordinal attributes which can be further used
> in a sklearn.pipeline.Pipeline.
> 
> Discretization is similar to constructing histograms for continuous data.
> However, histograms focus on counting features which fall into particular
> bins, whereas discretization focuses on assigning feature values to these bins.
> 
> KBinsDiscretizer implements different binning strategies, which can be
> selected with the `strategy` parameter. The 'uniform' strategy uses
> constant-width bins. The 'quantile' strategy uses the quantiles values to have
> equally populated bins in each feature. The 'kmeans' strategy defines bins based
> on a k-means clustering procedure performed on each feature independently.
>

- [ ] Approved   |   Edit needed:

---

### q016 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** What does Binarizer do, and why is its fit method a no-op?
**Expected answer / rule:** `Binarizer` thresholds numerical features into boolean values, and `fit` does nothing because each sample is treated independently of the others.
**Required facts (soft check):** `threshold`, `boolean`, `independently`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0051]** (`preprocessing.rst` > Feature binarization)
> Section: Feature binarization
> 
> **Feature binarization** is the process of **thresholding numerical
> features to get boolean values**. This can be useful for downstream
> probabilistic estimators that make assumption that the input data
> is distributed according to a multi-variate `Bernoulli distribution
> <https://en.wikipedia.org/wiki/Bernoulli_distribution>`_. For instance,
> this is the case for the sklearn.neural_network.BernoulliRBM.
> 
> It is also common among the text processing community to use binary
> feature values (probably to simplify the probabilistic reasoning) even
> if normalized counts (a.k.a. term frequencies) or TF-IDF valued features
> often perform slightly better in practice.
> 
> As for the Normalizer, the utility class
> Binarizer is meant to be used in the early stages of
> sklearn.pipeline.Pipeline. The `fit` method does nothing
> as each sample is treated independently of others::
> 
>   >>> X = [[ 1., -1.,  2.],
>   ...      [ 2.,  0.,  0.],
>   ...      [ 0.,  1., -1.]]
> 
>   >>> binarizer = preprocessing.Binarizer().fit(X)  # fit does nothing
>   >>> binarizer
>   Binarizer()
> 
>   >>> binarizer.transform(X)
>   array([[1., 0., 1.],
>          [1., 0., 0.],
>          [0., 1., 0.]])
>

- [ ] Approved   |   Edit needed:

---

### q017 | `dev` | `answerable` (`single_chunk`, `easy`)
**Question:** How do I get only interaction terms from PolynomialFeatures without squared terms?
**Expected answer / rule:** Set `interaction_only=True` when constructing `PolynomialFeatures`.
**Required facts (soft check):** `interaction_only=True`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0054]** (`preprocessing.rst` > Polynomial features)
> Section: Polynomial features
> 
> A simple and common method to use is polynomial features, which can get
> features' high-order and interaction terms. It is implemented in
> PolynomialFeatures::
> 
>     >>> import numpy as np
>     >>> from sklearn.preprocessing import PolynomialFeatures
>     >>> X = np.arange(6).reshape(3, 2)
>     >>> X
>     array([[0, 1],
>            [2, 3],
>            [4, 5]])
>     >>> poly = PolynomialFeatures(2)
>     >>> poly.fit_transform(X)
>     array([[ 1.,  0.,  1.,  0.,  0.,  1.],
>            [ 1.,  2.,  3.,  4.,  6.,  9.],
>            [ 1.,  4.,  5., 16., 20., 25.]])
> 
> The features of X have been transformed from (X_1, X_2) to
> (1, X_1, X_2, X_1^2, X_1X_2, X_2^2).
> 
> In some cases, only interaction terms among features are required, and it can
> be gotten with the setting `interaction_only=True`::
> 
>     >>> X = np.arange(9).reshape(3, 3)
>     >>> X
>     array([[0, 1, 2],
>            [3, 4, 5],
>            [6, 7, 8]])
>     >>> poly = PolynomialFeatures(degree=3, interaction_only=True)
>     >>> poly.fit_transform(X)
>     array([[  1.,   0.,   1.,   2.,   0.,   0.,   2.,   0.],
>            [  1.,   3.,   4.,   5.,  12.,  15.,  20.,  60.],
>            [  1.,   6.,   7.,   8.,  42.,  48.,  56., 336.]])
>

- [ ] Approved   |   Edit needed:

---

### q018 | `held_out` | `answerable` (`false_premise_correction`, `hard`)
**Question:** If I replace PolynomialFeatures with SplineTransformer, will it automatically generate interaction terms between pairs of features?
**Expected answer / rule:** No. `SplineTransformer` treats each feature separately and does not produce interaction terms. It uses a B-spline basis per feature, which stays flexible with low degree (usually 3) and avoids boundary oscillation (Runge phenomenon).
**Required facts (soft check):** `separately`, `interaction`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0056]** (`preprocessing.rst` > Spline transformer)
> Section: Spline transformer
> 
> Another way to add nonlinear terms instead of pure polynomials of features is
> to generate spline basis functions for each feature with the
> SplineTransformer. Splines are piecewise polynomials, parametrized by
> their polynomial degree and the positions of the knots. The
> SplineTransformer implements a B-spline basis, cf. the references
> below.
> 
> .. note::
> 
>     The SplineTransformer treats each feature separately, i.e. it
>     won't give you interaction terms.
> 
> Some of the advantages of splines over polynomials are:
>
> **[preprocessing_0057]** (`preprocessing.rst` > Spline transformer)
> Section: Spline transformer
> 
> .. note::
> 
>     The SplineTransformer treats each feature separately, i.e. it
>     won't give you interaction terms.
> 
> Some of the advantages of splines over polynomials are:
> 
> - B-splines are very flexible and robust if you keep a fixed low degree,
>   usually 3, and parsimoniously adapt the number of knots. Polynomials
>   would need a higher degree, which leads to the next point.
> - B-splines do not have oscillatory behaviour at the boundaries as have
>   polynomials (the higher the degree, the worse). This is known as `Runge's
>   phenomenon <https://en.wikipedia.org/wiki/Runge%27s_phenomenon>`_.
> - B-splines provide good options for extrapolation beyond the boundaries,
>   i.e. beyond the range of fitted values. Have a look at the option
>   `extrapolation`.
> - B-splines generate a feature matrix with a banded structure. For a single
>   feature, every row contains only `degree + 1` non-zero elements, which
>   occur consecutively and are even positive. This results in a matrix with
>   good numerical properties, e.g. a low condition number, in sharp contrast
>   to a matrix of polynomials, which goes under the name
>   `Vandermonde matrix <https://en.wikipedia.org/wiki/Vandermonde_matrix>`_.
>   A low condition number is important for stable algorithms of linear
>   models.
>

- [ ] Approved   |   Edit needed:

---

### q019 | `dev` | `answerable` (`single_chunk`, `medium`)
**Question:** How can I wrap a custom NumPy function like np.log1p into a scikit-learn pipeline step?
**Expected answer / rule:** Use `FunctionTransformer(np.log1p)` (optionally setting `validate=True` and `check_inverse=True` if providing an inverse function).
**Required facts (soft check):** `FunctionTransformer`
**Expected refusal:** `False`

**Source chunk text:**
> **[preprocessing_0060]** (`preprocessing.rst` > Custom transformers)
> Section: Custom transformers
> 
> Often, you will want to convert an existing Python function into a transformer
> to assist in data cleaning or processing. You can implement a transformer from
> an arbitrary function with FunctionTransformer. For example, to build
> a transformer that applies a log transformation in a pipeline, do::
> 
>     >>> import numpy as np
>     >>> from sklearn.preprocessing import FunctionTransformer
>     >>> transformer = FunctionTransformer(np.log1p, validate=True)
>     >>> X = np.array([[0, 1], [2, 3]])
>     >>> # Since FunctionTransformer is no-op during fit, we can call transform directly
>     >>> transformer.transform(X)
>     array([[0.        , 0.69314718],
>            [1.09861229, 1.38629436]])
> 
> You can ensure that `func` and `inverse_func` are the inverse of each other
> by setting `check_inverse=True` and calling `fit` before
> `transform`. Please note that a warning is raised and can be turned into an
> error with a `filterwarnings`::
> 
>   >>> import warnings
>   >>> warnings.filterwarnings("error", message=".*check_inverse*.",
>   ...                         category=UserWarning, append=False)
>

- [ ] Approved   |   Edit needed:

---

### q020 | `dev` | `answerable` (`two_chunk`, `medium`)
**Question:** In a scikit-learn Pipeline, what interface must intermediate steps implement, and how do pipelines reduce data leakage?
**Expected answer / rule:** Every estimator except the last must be a transformer (implementing a `transform` method), while the final step can be any estimator. Pipelines prevent test statistics from leaking into training during cross-validation by fitting transformers and predictors on the same training samples.
**Required facts (soft check):** `transform`, `leak`
**Expected refusal:** `False`

**Source chunk text:**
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
> **[compose_0003]** (`compose.rst` > Pipeline: chaining estimators)
> Section: Pipeline: chaining estimators
> 
> All estimators in a pipeline, except the last one, must be transformers
> (i.e. must have a transform method).
> The last estimator may be any type (transformer, classifier, etc.).
> 
> .. note::
> 
>     Calling `fit` on the pipeline is the same as calling `fit` on
>     each estimator in turn, `transform` the input and pass it on to the next step.
>     The pipeline has all the methods that the last estimator in the pipeline has,
>     i.e. if the last estimator is a classifier, the Pipeline can be used
>     as a classifier. If the last estimator is a transformer, again, so is the
>     pipeline.
>

- [ ] Approved   |   Edit needed:
