defmodule Scholar.FeatureSelection.SelectKBest do
  @moduledoc """
  Selects the `k` features with the highest scores.

  The scores are computed by a score function, such as
  `Scholar.FeatureSelection.chi2/3`, which receives `x` and `y`
  and returns one score per feature.
  """
  import Nx.Defn

  @derive {Nx.Container, containers: [:scores, :indices]}
  defstruct [:scores, :indices]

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

  `score_function` receives `x` and `y` and must return a tensor of
  shape `{num_features}`. On ties, the features with the highest
  indices are selected. `NaN` scores are treated as the lowest scores.

  ## Options

  #{NimbleOptions.docs(@opts_schema)}

  ## Return Values

  The function returns a struct with the following parameters:

    * `:scores` - Score of each feature.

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
    scores = score_function.(x, y)
    num_features = Nx.axis_size(scores, 0)

    ranking_scores =
      Nx.select(Nx.is_nan(scores), Nx.Constants.min_finite(Nx.type(scores)), scores)

    indices =
      ranking_scores
      |> Nx.argsort(stable: true)
      |> Nx.slice_along_axis(num_features - k, k)
      |> Nx.sort()

    %__MODULE__{scores: scores, indices: indices}
  end
end
