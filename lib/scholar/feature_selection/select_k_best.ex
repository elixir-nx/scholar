defmodule Scholar.FeatureSelection.SelectKBest do
  @moduledoc """
  Selects the `k` features with the highest scores.

  The scores are computed by a score function, such as
  `Scholar.FeatureSelection.chi2/3` or `Scholar.FeatureSelection.f_classif/3`
  for classification and `Scholar.FeatureSelection.f_regression/3` for
  regression, which receives `x` and `y` and returns the score of each
  feature, optionally with its p-value.
  """
  import Nx.Defn

  @derive {Nx.Container, containers: [:scores, :pvalues, :indices]}
  defstruct [:scores, :pvalues, :indices]

  opts = [
    k: [
      type: :pos_integer,
      required: true,
      doc: "Number of features to select."
    ]
  ]

  @opts_schema NimbleOptions.new!(opts)

  @doc """
  Scores the features of `x` with `score_function` and selects the `k` best.

  `score_function` receives `x` and `y` and must return the scores as a
  tensor of shape `{num_features}`, or a tuple `{scores, pvalues}`. On ties,
  the features with the highest indices are selected. `NaN` scores are treated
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
      iex> model = Scholar.FeatureSelection.SelectKBest.fit(x, y, score_function, k: 2)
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
    num_features = Nx.axis_size(x, 1)

    if opts[:k] > num_features do
      raise ArgumentError,
            "expected :k to be at most the number of features (#{num_features}), got: #{opts[:k]}"
    end

    fit_n(x, y, score_function, opts)
  end

  defnp fit_n(x, y, score_function, opts) do
    k = opts[:k]
    {scores, pvalues} = score_function.(x, y) |> scores_and_pvalues()
    num_features = Nx.axis_size(scores, 0)

    ranking_scores =
      Nx.select(Nx.is_nan(scores), Nx.Constants.min_finite(Nx.type(scores)), scores)

    indices =
      ranking_scores
      |> Nx.argsort(stable: true)
      |> Nx.slice_along_axis(num_features - k, k)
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
      iex> model = Scholar.FeatureSelection.SelectKBest.fit(x, y, score_function, k: 2)
      iex> Scholar.FeatureSelection.SelectKBest.transform(model, Nx.tensor([[7, 1, 0], [0, 3, 5]]))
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
  Selects the `k` best features of `x` and returns only those features.

  See `fit/4` for the options.

  ## Examples

      iex> x = Nx.tensor([[5, 2, 0], [3, 2, 0], [4, 2, 1], [2, 2, 0], [1, 2, 3], [1, 2, 2], [1, 2, 4], [1, 2, 1], [1, 2, 2], [1, 2, 3]])
      iex> y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
      iex> score_function = &Scholar.FeatureSelection.chi2(&1, &2, num_classes: 2)
      iex> Scholar.FeatureSelection.SelectKBest.fit_transform(x, y, score_function, k: 1)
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
