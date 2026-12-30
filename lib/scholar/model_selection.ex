defmodule Scholar.ModelSelection do
  @moduledoc """
  Module containing cross validation, splitting function, and other model selection methods.
  """

  @doc """
  Perform K-Fold split on the given data.

  When the number of samples is not divisible by `k`, the first folds get one
  more sample than the others.

  ## Examples

      iex> x = Nx.iota({7, 2})
      iex> Scholar.ModelSelection.k_fold_split(x, 2) |> Enum.to_list()
      [
        {Nx.tensor(
          [
            [8, 9],
            [10, 11],
            [12, 13]
          ]
        ),
        Nx.tensor(
          [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7]
          ]
        )},
        {Nx.tensor(
          [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7]
          ]
        ),
        Nx.tensor(
          [
            [8, 9],
            [10, 11],
            [12, 13]
          ]
        )}
      ]
  """
  def k_fold_split(x, k) do
    Stream.resource(
      fn ->
        x = Nx.tensor(x)
        n = Nx.axis_size(x, 0)
        {fold_size, extra} = {div(n, k), rem(n, k)}

        # The first `extra` folds take one more sample, so that no sample is left out.
        slices =
          for i <- 0..(k - 1) do
            first = i * fold_size + min(i, extra)
            size = fold_size + if(i < extra, do: 1, else: 0)
            first..(first + size - 1)//1
          end

        {slices, 0, k}
      end,
      fn
        {list, k, k} ->
          {:halt, {list, k, k}}

        {list, current, k} ->
          {left, [test | right]} = Enum.split(list, current)

          tensors =
            case {left, right} do
              {[], _} ->
                x[concat_ranges(right)]

              {_, []} ->
                x[concat_ranges(left)]

              {[_ | _], [_ | _]} ->
                Nx.concatenate([x[concat_ranges(left)], x[concat_ranges(right)]])
            end

          {[{tensors, x[test]}], {list, current + 1, k}}
      end,
      fn _ -> :ok end
    )
  end

  # Receive a list of contiguous ranges and returns a range with first first and last last.
  defp concat_ranges([first.._//1 | _] = list), do: first..last_last(list)

  defp last_last([_..last//1]), do: last
  defp last_last([_ | tail]), do: last_last(tail)

  @doc """
  General interface of cross validation.

  ## Examples

      iex> folding_fun = fn x -> Scholar.ModelSelection.k_fold_split(x, 3) end
      iex> scoring_fun = fn x, y ->
      ...>   {x_train, x_test} = x
      ...>   {y_train, y_test} = y
      ...>   model = Scholar.Linear.LinearRegression.fit(x_train, y_train, fit_intercept?: true)
      ...>   y_pred = Scholar.Linear.LinearRegression.predict(model, x_test)
      ...>   mse = Scholar.Metrics.Regression.mean_square_error(y_test, y_pred)
      ...>   mae = Scholar.Metrics.Regression.mean_absolute_error(y_test, y_pred)
      ...>   [mse, mae]
      ...> end
      iex> x = Nx.iota({7, 2})
      iex> y = Nx.tensor([0, 1, 2, 0, 1, 1, 0])
      iex> Scholar.ModelSelection.cross_validate(x, y, folding_fun, scoring_fun)
      #Nx.Tensor<
        f32[2][3]
        [
          [0.9166667, 0.34506577, 0.725],
          [0.8333333, 0.5223881, 0.65000004]
        ]
      >
  """
  def cross_validate(x, y, folding_fun, scoring_fun)
      when is_function(folding_fun, 1) and is_function(scoring_fun, 2) do
    Stream.zip([folding_fun.(x), folding_fun.(y)])
    |> Enum.map(fn {x, y} -> scoring_fun.(x, y) |> Nx.stack() end)
    |> Nx.stack(axis: 1)
  end

  @doc """
  General interface of weighted cross validation.

  ## Examples

      iex> folding_fun = fn x -> Scholar.ModelSelection.k_fold_split(x, 3) end
      iex> scoring_fun = fn x, y, weights ->
      ...>   {x_train, x_test} = x
      ...>   {y_train, y_test} = y
      ...>   {weights_train, _weights_test} = weights
      ...>   model = Scholar.Linear.LinearRegression.fit(x_train, y_train, fit_intercept?: true, sample_weights: weights_train)
      ...>   y_pred = Scholar.Linear.LinearRegression.predict(model, x_test)
      ...>   mse = Scholar.Metrics.Regression.mean_square_error(y_test, y_pred)
      ...>   mae = Scholar.Metrics.Regression.mean_absolute_error(y_test, y_pred)
      ...>   [mse, mae]
      ...> end
      iex> x = Nx.iota({7, 2})
      iex> y = Nx.tensor([0, 1, 2, 0, 1, 1, 0])
      iex> weights = Nx.tensor([1, 2, 1, 2, 1, 2, 1])
      iex> Scholar.ModelSelection.weighted_cross_validate(x, y, weights, folding_fun, scoring_fun)
      #Nx.Tensor<
        f32[2][3]
        [
          [1.4084023, 0.37960225, 0.2959184],
          [0.9545455, 0.5163934, 0.5]
        ]
      >
  """
  def weighted_cross_validate(x, y, weights, folding_fun, scoring_fun)
      when is_function(folding_fun, 1) and is_function(scoring_fun, 3) do
    Stream.zip([folding_fun.(x), folding_fun.(y), folding_fun.(weights)])
    |> Enum.map(fn {x, y, weights} -> scoring_fun.(x, y, weights) |> Nx.stack() end)
    |> Nx.stack(axis: 1)
  end

  defp combinations([]), do: [[]]

  defp combinations([{name, values} | opts]) do
    for subcombination <- combinations(opts), value <- values do
      [{name, value} | subcombination]
    end
  end

  @doc """
  General interface of grid search.

  The `opts` must be a keyword list of list values, which will become different
  combinations to perform the grid search on.

  ## Examples

      iex> folding_fun = fn x -> Scholar.ModelSelection.k_fold_split(x, 3) end
      iex> scoring_fun = fn x, y, opts ->
      ...>   {x_train, x_test} = x
      ...>   {y_train, y_test} = y
      ...>   model = Scholar.Linear.LogisticRegression.fit(x_train, y_train, opts)
      ...>   y_pred = Scholar.Linear.LogisticRegression.predict(model, x_test)
      ...>   mse = Scholar.Metrics.Regression.mean_square_error(y_test, y_pred)
      ...>   mae = Scholar.Metrics.Regression.mean_absolute_error(y_test, y_pred)
      ...>   [mse, mae]
      ...> end
      iex> x = Nx.iota({7, 2})
      iex> y = Nx.tensor([0, 1, 2, 0, 1, 1, 0])
      iex> opts = [
      ...>   num_classes: [3],
      ...>   max_iterations: [10, 20, 50],
      ...>   alpha: [0.0, 0.1, 1.0],
      ...> ]
      iex> Scholar.ModelSelection.grid_search(x, y, folding_fun, scoring_fun, opts)
  """
  def grid_search(x, y, folding_fun, scoring_fun, opts)
      when is_list(opts) and is_function(folding_fun, 1) and is_function(scoring_fun, 3) do
    params = combinations(opts)

    for param <- params do
      scoring_fun = &scoring_fun.(&1, &2, param)

      %{
        hyperparameters: param,
        score: Nx.mean(cross_validate(x, y, folding_fun, scoring_fun), axes: [1])
      }
    end
  end

  @doc """
  General interface of weighted grid search.

  If you want to use `opts` in some functions inside `scoring_fun`, you need to pass it as a parameter
  like in the example below.

  ## Examples

      iex> folding_fun = fn x -> Scholar.ModelSelection.k_fold_split(x, 3) end
      iex> scoring_fun = fn x, y, weights, opts ->
      ...>   {x_train, x_test} = x
      ...>   {y_train, y_test} = y
      ...>   {weights_train, _weights_test} = weights
      ...>   opts = Keyword.put(opts, :sample_weights, weights_train)
      ...>   model = Scholar.Linear.RidgeRegression.fit(x_train, y_train, opts)
      ...>   y_pred = Scholar.Linear.RidgeRegression.predict(model, x_test)
      ...>   mse = Scholar.Metrics.Regression.mean_square_error(y_test, y_pred)
      ...>   mae = Scholar.Metrics.Regression.mean_absolute_error(y_test, y_pred)
      ...>   [mse, mae]
      ...> end
      iex> x = Nx.iota({7, 2})
      iex> y = Nx.tensor([0, 1, 2, 0, 1, 1, 0])
      iex> weights = [Nx.tensor([1, 2, 1, 2, 1, 2, 1]), Nx.tensor([2, 1, 2, 1, 2, 1, 2])]
      iex> opts = [
      ...>   alpha: [0, 1, 5],
      ...>   fit_intercept?: [true, false],
      ...> ]
      iex> Scholar.ModelSelection.weighted_grid_search(x, y, weights, folding_fun, scoring_fun, opts)
  """
  def weighted_grid_search(x, y, weights, folding_fun, scoring_fun, opts)
      when is_list(weights) and is_list(opts) and is_function(folding_fun, 1) and
             is_function(scoring_fun, 4) do
    params = combinations(opts)

    for weight <- weights,
        param <- params do
      scoring_fun = &scoring_fun.(&1, &2, &3, param)

      %{
        weights: weight,
        hyperparameters: param,
        score:
          Nx.mean(weighted_cross_validate(x, y, weight, folding_fun, scoring_fun),
            axes: [1]
          )
      }
    end
  end
end
