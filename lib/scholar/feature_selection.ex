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
end
