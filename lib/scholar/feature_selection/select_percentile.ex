defmodule Scholar.FeatureSelection.SelectPercentile do
  @moduledoc """
  Selects the features with scores in the given highest percentile.

  The scores are computed by a score function, such as
  `Scholar.FeatureSelection.chi2/3` or `Scholar.FeatureSelection.f_classif/3`
  for classification and `Scholar.FeatureSelection.f_regression/3` for
  regression, which receives `x` and `y` and returns the score of each
  feature, optionally with its p-value.

  The number of selected features depends only on the number of features
  and on `:percentile`, so it is known at compile time. It is the number of
  features above the `100 - percentile` percentile of the scores when there
  are no ties, which is what scikit-learn selects in that case. When scores
  are tied, scikit-learn may select a different number of features.
  """
  import Nx.Defn

  @derive {Nx.Container, containers: [:scores, :pvalues, :indices]}
  defstruct [:scores, :pvalues, :indices]

  opts = [
    percentile: [
      type: {:custom, Scholar.Options, :positive_number, []},
      default: 10,
      doc: "Percentage of features to select, at most 100."
    ]
  ]

  @opts_schema NimbleOptions.new!(opts)

  @doc """
  Scores the features of `x` with `score_function` and selects the ones in
  the highest `:percentile`.

  `score_function` receives `x` and `y` and must return the scores as a
  tensor of shape `{num_features}`, or a tuple `{scores, pvalues}`. On ties,
  the features with the lowest indices are selected. `NaN` scores are treated
  as the lowest scores.

  ## Options

  #{NimbleOptions.docs(@opts_schema)}

  ## Return Values

  The function returns a struct with the following parameters:

    * `:scores` - Score of each feature.

    * `:pvalues` - P-value of each feature, or NaN when `score_function`
      returns only the scores.

    * `:indices` - Indices of the selected features, in ascending order.

  ## Examples

      iex> x = Nx.tensor([[5, 2, 0], [3, 2, 0], [4, 2, 1], [2, 2, 0], [1, 2, 3], [1, 2, 2], [1, 2, 4], [1, 2, 1], [1, 2, 2], [1, 2, 3]])
      iex> y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
      iex> score_function = &Scholar.FeatureSelection.chi2(&1, &2, num_classes: 2)
      iex> model = Scholar.FeatureSelection.SelectPercentile.fit(x, y, score_function, percentile: 60)
      iex> model.indices
      #Nx.Tensor<
        s32[2]
        [0, 2]
      >
  """
  deftransform fit(x, y, score_function, opts \\ []) do
    if Nx.rank(x) != 2 do
      raise ArgumentError,
            "expected x to have shape {num_samples, num_features}, got tensor with shape: #{inspect(Nx.shape(x))}"
    end

    opts = NimbleOptions.validate!(opts, @opts_schema)
    percentile = opts[:percentile]
    num_features = Nx.axis_size(x, 1)

    if percentile > 100 do
      raise ArgumentError, "expected :percentile to be at most 100, got: #{inspect(percentile)}"
    end

    num_selected =
      if percentile == 100, do: num_features, else: ceil((num_features - 1) * percentile / 100)

    if num_selected == 0 do
      raise ArgumentError,
            "expected :percentile to select at least one of the #{num_features} features, got: #{inspect(percentile)}"
    end

    fit_n(x, y, score_function, num_selected: num_selected)
  end

  defnp fit_n(x, y, score_function, opts) do
    {scores, pvalues} = score_function.(x, y) |> scores_and_pvalues()

    ranking_scores =
      Nx.select(Nx.is_nan(scores), Nx.Constants.min_finite(Nx.type(scores)), scores)

    indices =
      ranking_scores
      |> Nx.argsort(direction: :desc, stable: true)
      |> Nx.slice_along_axis(0, opts[:num_selected])
      |> Nx.sort()

    %__MODULE__{scores: scores, pvalues: pvalues, indices: indices}
  end

  deftransformp scores_and_pvalues({scores, pvalues}), do: {scores, pvalues}

  deftransformp scores_and_pvalues(scores) do
    nan = Nx.Constants.nan(Nx.Type.to_floating(Nx.type(scores)))
    {scores, Nx.broadcast(nan, scores)}
  end

  @doc """
  Keeps only the features of `x` selected by a fitted model.

  ## Examples

      iex> x = Nx.tensor([[5, 2, 0], [3, 2, 0], [4, 2, 1], [2, 2, 0], [1, 2, 3], [1, 2, 2], [1, 2, 4], [1, 2, 1], [1, 2, 2], [1, 2, 3]])
      iex> y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
      iex> score_function = &Scholar.FeatureSelection.chi2(&1, &2, num_classes: 2)
      iex> model = Scholar.FeatureSelection.SelectPercentile.fit(x, y, score_function, percentile: 60)
      iex> Scholar.FeatureSelection.SelectPercentile.transform(model, Nx.tensor([[7, 1, 0], [0, 3, 5]]))
      #Nx.Tensor<
        s32[2][2]
        [
          [7, 0],
          [0, 5]
        ]
      >
  """
  defn transform(%__MODULE__{indices: indices}, x) do
    Nx.take(x, indices, axis: 1)
  end

  @doc """
  Selects the features of `x` in the highest `:percentile` and returns
  only those features.

  See `fit/4` for the options.

  ## Examples

      iex> x = Nx.tensor([[5, 2, 0], [3, 2, 0], [4, 2, 1], [2, 2, 0], [1, 2, 3], [1, 2, 2], [1, 2, 4], [1, 2, 1], [1, 2, 2], [1, 2, 3]])
      iex> y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
      iex> score_function = &Scholar.FeatureSelection.chi2(&1, &2, num_classes: 2)
      iex> Scholar.FeatureSelection.SelectPercentile.fit_transform(x, y, score_function, percentile: 50)
      #Nx.Tensor<
        s32[10][1]
        [
          [0],
          [0],
          [1],
          [0],
          [3],
          [2],
          [4],
          [1],
          [2],
          [3]
        ]
      >
  """
  defn fit_transform(x, y, score_function, opts \\ []) do
    x
    |> fit(y, score_function, opts)
    |> transform(x)
  end
end
