defmodule Scholar.FeatureSelection do
  @moduledoc """
  Functions to score features for feature selection.

  All of the functions in this module are implemented as
  numerical functions and can be JIT or AOT compiled with
  any supported `Nx` compiler.
  """

  import Nx.Defn
  import Scholar.Shared

  chi2_schema = [
    num_classes: [
      type: :pos_integer,
      required: true,
      doc: "Number of different classes in `y`."
    ]
  ]

  @chi2_schema NimbleOptions.new!(chi2_schema)

  f_classif_schema = [
    num_classes: [
      type: :pos_integer,
      required: true,
      doc: "Number of different classes in `y`."
    ]
  ]

  @f_classif_schema NimbleOptions.new!(f_classif_schema)

  f_regression_schema = [
    center: [
      type: :boolean,
      default: true,
      doc: "Whether to center `x` and `y` before computing the correlation."
    ],
    force_finite: [
      type: :boolean,
      default: true,
      doc: """
      Whether to replace the scores of constant features, or of all features
      when `y` is constant, by 0, and the scores of perfectly correlated
      features by the maximum finite value. Otherwise they are NaN and
      infinity, respectively.
      """
    ]
  ]

  @f_regression_schema NimbleOptions.new!(f_regression_schema)

  @doc """
  Computes the chi-squared statistic between each feature and the target.

  For each feature, the observed value is the sum of the feature over
  the samples of each class, and the expected value is the total of the
  feature split among the classes according to their frequency in `y`.
  Features with a higher score depend more on the class.

  `x` must contain non-negative values, such as counts or frequencies.
  Negative values are not checked and give meaningless scores.
  `y` must contain integers between 0 and `num_classes` - 1 (inclusive).
  Classes without samples in `y` are ignored.

  ## Options

  #{NimbleOptions.docs(@chi2_schema)}

  ## Return Values

  Returns a tensor of shape `{num_features}` with the score of each feature.

  ## Examples

      iex> x = Nx.tensor([[5, 2], [3, 2], [4, 2], [2, 2], [1, 2], [1, 2], [1, 2], [1, 2], [1, 2], [1, 2]])
      iex> y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
      iex> Scholar.FeatureSelection.chi2(x, y, num_classes: 2)
      #Nx.Tensor<
        f32[2]
        [7.5, 0.0]
      >
  """
  deftransform chi2(x, y, opts \\ []) do
    validate_input!(x, y)
    chi2_n(x, y, NimbleOptions.validate!(opts, @chi2_schema))
  end

  defnp chi2_n(x, y, opts) do
    x = to_float(x)

    classes = Nx.iota({1, opts[:num_classes]}, axis: 1)
    y_one_hot = Nx.as_type(Nx.new_axis(y, 1) == classes, Nx.type(x))

    observed = Nx.dot(y_one_hot, [0], x, [0])

    total = Nx.sum(x, axes: [0])
    class_fraction = Nx.mean(y_one_hot, axes: [0])
    expected = Nx.outer(class_fraction, total)

    terms = (observed - expected) ** 2 / expected
    # classes absent from y would give 0 / 0
    empty_class = Nx.broadcast(Nx.new_axis(class_fraction, 1) == 0, terms)
    terms = Nx.select(empty_class, 0, terms)

    Nx.sum(terms, axes: [0])
  end

  @doc """
  Computes the ANOVA F-value between each feature and the target.

  For each feature, the F-value is the ratio between the variance of the
  class means and the variance within each class. Features with a higher
  score separate the classes better.

  `y` must contain integers between 0 and `num_classes` - 1 (inclusive).
  Classes without samples in `y` are ignored.

  ## Options

  #{NimbleOptions.docs(@f_classif_schema)}

  ## Return Values

  Returns a tensor of shape `{num_features}` with the score of each feature.

  ## Examples

      iex> x = Nx.tensor([[5, 1], [3, 3], [4, 2], [1, 3], [0, 2], [2, 4]])
      iex> y = Nx.tensor([0, 0, 0, 1, 1, 1])
      iex> Scholar.FeatureSelection.f_classif(x, y, num_classes: 2)
      #Nx.Tensor<
        f32[2]
        [13.5, 1.5]
      >
  """
  deftransform f_classif(x, y, opts \\ []) do
    validate_input!(x, y)
    f_classif_n(x, y, NimbleOptions.validate!(opts, @f_classif_schema))
  end

  defnp f_classif_n(x, y, opts) do
    x = to_float(x)

    classes = Nx.iota({1, opts[:num_classes]}, axis: 1)
    y_one_hot = Nx.as_type(Nx.new_axis(y, 1) == classes, Nx.type(x))

    class_counts = Nx.sum(y_one_hot, axes: [0])
    class_sums = Nx.dot(y_one_hot, [0], x, [0])
    # classes absent from y would give 0 / 0
    class_means = class_sums / Nx.new_axis(Nx.max(class_counts, 1), 1)

    mean = Nx.mean(x, axes: [0])
    between = Nx.sum(Nx.new_axis(class_counts, 1) * (class_means - mean) ** 2, axes: [0])
    within = Nx.sum((x - Nx.dot(y_one_hot, class_means)) ** 2, axes: [0])

    num_classes = Nx.sum(class_counts > 0)
    num_samples = Nx.axis_size(x, 0)

    between / (num_classes - 1) / (within / (num_samples - num_classes))
  end

  @doc """
  Computes the F-value of a univariate linear regression between each
  feature and the target.

  The F-value is computed from the correlation `r` between the feature
  and `y` as `r ** 2 / (1 - r ** 2) * degrees_of_freedom`, where the
  degrees of freedom are the number of samples minus 2, or minus 1 when
  `:center` is `false`. Features with a higher score are more linearly
  related to the target.

  ## Options

  #{NimbleOptions.docs(@f_regression_schema)}

  ## Return Values

  Returns a tensor of shape `{num_features}` with the score of each feature.

  ## Examples

      iex> x = Nx.tensor([[1, 3], [2, 4], [1, 1], [3, 2], [4, 5]])
      iex> y = Nx.tensor([1, 3, 2, 4, 5])
      iex> Scholar.FeatureSelection.f_regression(x, y)
      #Nx.Tensor<
        f32[2]
        [48.0, 1.0]
      >
  """
  deftransform f_regression(x, y, opts \\ []) do
    validate_input!(x, y)
    f_regression_n(x, y, NimbleOptions.validate!(opts, @f_regression_schema))
  end

  defnp f_regression_n(x, y, opts) do
    x = to_float(x)
    y = to_float(y)

    {x, y, degrees_of_freedom} =
      if opts[:center] do
        {x - Nx.mean(x, axes: [0]), y - Nx.mean(y), Nx.axis_size(x, 0) - 2}
      else
        {x, y, Nx.axis_size(x, 0) - 1}
      end

    x = x / Nx.LinAlg.norm(x, axes: [0])
    y = Nx.new_axis(y / Nx.LinAlg.norm(y), 1)
    correlation = Nx.sum(x * y, axes: [0])

    # same as 1 - r ** 2, without the cancellation when r is close to 1
    unexplained = Nx.sum((x - y) ** 2, axes: [0]) * Nx.sum((x + y) ** 2, axes: [0]) / 4
    scores = degrees_of_freedom * correlation ** 2 / unexplained

    if opts[:force_finite] do
      scores = Nx.select(Nx.is_nan(scores), 0, scores)
      Nx.select(Nx.is_infinity(scores), Nx.Constants.max_finite(Nx.type(scores)), scores)
    else
      scores
    end
  end

  defp validate_input!(x, y) do
    if Nx.rank(x) != 2 do
      raise ArgumentError,
            "expected x to have shape {num_samples, num_features}, got tensor with shape: #{inspect(Nx.shape(x))}"
    end

    if Nx.rank(y) != 1 do
      raise ArgumentError,
            "expected y to have shape {num_samples}, got tensor with shape: #{inspect(Nx.shape(y))}"
    end

    if Nx.axis_size(x, 0) != Nx.axis_size(y, 0) do
      raise ArgumentError,
            "expected x and y to have the same number of samples, got #{Nx.axis_size(x, 0)} and #{Nx.axis_size(y, 0)}"
    end
  end
end
