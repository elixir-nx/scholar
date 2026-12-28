defmodule Scholar.FeatureSelection.VarianceThreshold do
  @moduledoc """
  Selects the features with variance above a threshold.

  It looks only at `x`, not at the targets, so it can be used
  for unsupervised learning. By default it removes the constant
  features.

  The number of selected features depends on the data, so `transform/2`
  and `fit_transform/2` cannot be called inside `defn`. `fit/2` can.
  """
  import Nx.Defn

  @derive {Nx.Container, containers: [:variances, :mask]}
  defstruct [:variances, :mask]

  opts = [
    threshold: [
      type: {:custom, Scholar.Options, :non_negative_number, []},
      default: 0.0,
      doc: "Features with variance lower than or equal to this threshold are removed."
    ]
  ]

  @opts_schema NimbleOptions.new!(opts)

  @doc """
  Computes the variance of each feature of `x` and selects the features
  with variance above `:threshold`.

  Constant features are never selected, even when rounding gives them
  a tiny positive variance.

  ## Options

  #{NimbleOptions.docs(@opts_schema)}

  ## Return Values

  The function returns a struct with the following parameters:

    * `:variances` - Variance of each feature.

    * `:mask` - Mask of the selected features, `1` for selected and `0` otherwise.

  ## Examples

      iex> x = Nx.tensor([[0, 2, 0, 3], [0, 1, 4, 3], [0, 1, 1, 3]])
      iex> model = Scholar.FeatureSelection.VarianceThreshold.fit(x)
      iex> model.variances
      #Nx.Tensor<
        f32[4]
        [0.0, 0.22222221, 2.888889, 0.0]
      >
      iex> model.mask
      #Nx.Tensor<
        u8[4]
        [0, 1, 1, 0]
      >
  """
  deftransform fit(x, opts \\ []) do
    if Nx.rank(x) != 2 do
      raise ArgumentError,
            "expected x to have shape {num_samples, num_features}, got tensor with shape: #{inspect(Nx.shape(x))}"
    end

    opts = NimbleOptions.validate!(opts, @opts_schema)
    fit_n(x, opts)
  end

  defnp fit_n(x, opts) do
    variances = Nx.variance(x, axes: [0])
    constant = Nx.reduce_max(x, axes: [0]) == Nx.reduce_min(x, axes: [0])
    mask = variances > opts[:threshold] and not constant
    %__MODULE__{variances: variances, mask: mask}
  end

  @doc """
  Keeps only the features of `x` selected by a fitted model.

  It raises if the model selected no features.

  ## Examples

      iex> x = Nx.tensor([[0, 2, 0, 3], [0, 1, 4, 3], [0, 1, 1, 3]])
      iex> model = Scholar.FeatureSelection.VarianceThreshold.fit(x)
      iex> Scholar.FeatureSelection.VarianceThreshold.transform(model, Nx.tensor([[7, 1, 0, 2], [0, 3, 5, 1]]))
      #Nx.Tensor<
        s32[2][2]
        [
          [1, 0],
          [3, 5]
        ]
      >
  """
  def transform(%__MODULE__{mask: mask}, x) do
    num_features = Nx.size(mask)

    if Nx.rank(x) != 2 or Nx.axis_size(x, 1) != num_features do
      raise ArgumentError,
            "expected x to have shape {num_samples, #{num_features}}, got tensor with shape: #{inspect(Nx.shape(x))}"
    end

    num_selected = mask |> Nx.sum() |> Nx.to_number()

    if num_selected == 0 do
      raise ArgumentError, "no feature has variance above the threshold"
    end

    indices =
      mask
      |> Nx.argsort(direction: :desc, stable: true)
      |> Nx.slice_along_axis(0, num_selected)

    Nx.take(x, indices, axis: 1)
  end

  @doc """
  Selects the features of `x` with variance above `:threshold` and
  returns only those features.

  See `fit/2` for the options.

  ## Examples

      iex> x = Nx.tensor([[0, 2, 0, 3], [0, 1, 4, 3], [0, 1, 1, 3]])
      iex> Scholar.FeatureSelection.VarianceThreshold.fit_transform(x)
      #Nx.Tensor<
        s32[3][2]
        [
          [2, 0],
          [1, 4],
          [1, 1]
        ]
      >
  """
  def fit_transform(x, opts \\ []) do
    x
    |> fit(opts)
    |> transform(x)
  end
end
