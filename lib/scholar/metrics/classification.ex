defmodule Scholar.Metrics.Classification do
  @moduledoc """
  Classification Metric functions.

  Metrics are used to measure the performance and compare
  the performance of any kind of classifier in
  easy-to-understand terms.

  All of the functions in this module are implemented as
  numerical functions and can be JIT or AOT compiled with
  any supported `Nx` compiler.

  ## Batching

  Most metrics accept an `:axes` option, which lists the axes holding
  the samples. The metric is computed over those axes and the remaining
  axes are treated as batch axes. By default, the metric is computed
  over all elements of the given tensors.

  Note this differs from scikit-learn for 2-dimensional inputs without
  `:axes`: scikit-learn treats them as multilabel indicators, so its
  `accuracy_score` and `zero_one_loss` compare whole rows (subset accuracy),
  while this module compares individual elements. Scikit's subset accuracy
  can be computed with:

      Nx.mean(Nx.all(Nx.equal(y_true, y_pred), axes: [1]))

  The curve-based metrics (`roc_curve/4`, `precision_recall_curve/4`,
  `det_curve/4`, and the scores built on top of them) do not support
  batching, as the length of their outputs depends on the data.
  """

  import Nx.Defn, except: [assert_shape: 2, assert_shape_pattern: 2]
  import Scholar.Shared
  alias Scholar.Integrate

  axes_schema = [
    axes: [
      type: {:custom, Scholar.Options, :axes, []},
      doc: """
      Axes to calculate the metric over. By default the metric is calculated
      over the whole tensors. The remaining axes are treated as batch axes.
      """
    ]
  ]

  general_schema =
    axes_schema ++
      [
        num_classes: [
          required: true,
          type: :pos_integer,
          doc: "Number of classes contained in the input tensors"
        ]
      ]

  sample_weights_type =
    {:or,
     [{:custom, Scholar.Options, :weights, []}, {:custom, Scholar.Options, :multi_weights, []}]}

  f1_score_schema =
    general_schema ++
      [
        average: [
          type: {:in, [:micro, :macro, :weighted, :none]},
          default: :none,
          doc: """
          This determines the type of averaging performed on the data.

          * `:macro` - Calculate metrics for each label, and find their unweighted mean.
          This does not take label imbalance into account.

          * `:weighted` - Calculate metrics for each label, and find their average weighted by
          support (the number of true instances for each label).

          * `:micro` - Calculate metrics globally by counting the total true positives,
          false negatives and false positives.

          * `:none` - The F-score values for each class are returned.
          """
        ]
      ]

  fbeta_score_schema = f1_score_schema

  precision_recall_fscore_support_schema =
    general_schema ++
      [
        average: [
          type: {:in, [:micro, :macro, :weighted, :none]},
          default: :none,
          doc: """
          This determines the type of averaging performed on the data.

          * `:macro` - Calculate metrics for each label, and find their unweighted mean.
          This does not take label imbalance into account.

          * `:weighted` - Calculate metrics for each label, and find their average weighted by
          support (the number of true instances for each label).

          * `:micro` - Calculate metrics globally by counting the total true positives,
          false negatives and false positives.

          * `:none` - The F-score values for each class are returned.
          """
        ],
        beta: [
          type: {:custom, Scholar.Options, :beta, []},
          default: 1,
          doc: """
          Determines the weight of recall in the combined score.
          For values of `beta` > 1 it gives more weight to recall, while `beta` < 1 favors precision.
          """
        ]
      ]

  confusion_matrix_schema =
    general_schema ++
      [
        sample_weights: [
          type: sample_weights_type,
          doc: """
          Sample weights of the observations. Either a scalar or
          a tensor (or list) with the same shape as `y_true`.
          """
        ],
        normalize: [
          type: {:in, [true, :predicted, :all]},
          doc: """
          Normalizes confusion matrix over the `:true` (rows), `:predicted` (columns)
          conditions or `:all` the population. If `nil`, confusion matrix will not be normalized.
          """
        ]
      ]

  brier_score_loss_schema =
    axes_schema ++
      [
        sample_weights: [
          type: sample_weights_type,
          default: 1.0,
          doc: """
          Sample weights of the observations. Either a scalar or
          a tensor (or list) with the same shape as `y_true`.
          """
        ],
        pos_label: [
          type: :integer,
          default: 1,
          doc: """
          Label of the positive class.
          """
        ]
      ]

  balanced_accuracy_schema =
    general_schema ++
      [
        sample_weights: [
          type: sample_weights_type,
          doc: """
          Sample weights of the observations. Either a scalar or
          a tensor (or list) with the same shape as `y_true`.
          """
        ],
        adjusted: [
          type: :boolean,
          default: false,
          doc: """
          If `true`, the balanced accuracy is adjusted for chance
          (depends on the number of classes).
          """
        ]
      ]

  cohen_kappa_schema =
    general_schema ++
      [
        weights: [
          type: sample_weights_type,
          doc: """
          Sample weights of the observations. Either a scalar or
          a tensor (or list) with the same shape as `y1`.
          """
        ],
        weighting_type: [
          type: {:in, [:linear, :quadratic]},
          doc: """
          Weighting type to calculate the score.
          """
        ]
      ]

  accuracy_schema =
    axes_schema ++
      [
        normalize: [
          type: :boolean,
          default: true,
          doc: """
          If `true`, return the fraction of correctly classified samples.
          Otherwise, return the number of correctly classified samples.
          """
        ]
      ]

  log_loss_schema =
    general_schema ++
      [
        normalize: [
          type: :boolean,
          default: true,
          doc: """
          If `true`, return the mean loss over the samples.
          Otherwise, return the sum of losses over the samples.
          """
        ],
        sample_weights: [
          type: sample_weights_type,
          default: 1.0,
          doc: """
          Sample weights of the observations. Either a scalar or
          a tensor (or list) with the same shape as `y_true`.
          """
        ]
      ]

  top_k_accuracy_score_schema =
    general_schema ++
      [
        k: [
          type: :integer,
          default: 5,
          doc: """
          Number of top elements to look at for computing accuracy.
          """
        ],
        normalize: [
          type: :boolean,
          default: true,
          doc: """
          If `true`, return the fraction of correctly classified samples.
          Otherwise, return the number of correctly classified samples.
          """
        ]
      ]

  zero_one_loss_schema =
    axes_schema ++
      [
        normalize: [
          type: :boolean,
          default: true,
          doc: """
          If `true`, return the fraction of incorrectly classified samples.
          Otherwise, return the number of incorrectly classified samples.
          """
        ]
      ]

  @general_schema NimbleOptions.new!(general_schema)
  @confusion_matrix_schema NimbleOptions.new!(confusion_matrix_schema)
  @balanced_accuracy_schema NimbleOptions.new!(balanced_accuracy_schema)
  @cohen_kappa_schema NimbleOptions.new!(cohen_kappa_schema)
  @fbeta_score_schema NimbleOptions.new!(fbeta_score_schema)
  @f1_score_schema NimbleOptions.new!(f1_score_schema)
  @precision_recall_fscore_support_schema NimbleOptions.new!(
                                            precision_recall_fscore_support_schema
                                          )
  @brier_score_loss_schema NimbleOptions.new!(brier_score_loss_schema)
  @axes_schema NimbleOptions.new!(axes_schema)
  @accuracy_schema NimbleOptions.new!(accuracy_schema)
  @log_loss_schema NimbleOptions.new!(log_loss_schema)
  @top_k_accuracy_score_schema NimbleOptions.new!(top_k_accuracy_score_schema)
  @zero_one_loss_schema NimbleOptions.new!(zero_one_loss_schema)

  # Standard Metrics

  @doc ~S"""
  Computes the accuracy of the given predictions
  for binary and multi-class classification problems.

  ## Options

  #{NimbleOptions.docs(@accuracy_schema)}

  ## Examples

      iex> Scholar.Metrics.Classification.accuracy(Nx.tensor([1, 0, 0]), Nx.tensor([1, 0, 1]))
      #Nx.Tensor<
        f32
        0.6666667
      >

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.accuracy(y_true, y_pred)
      #Nx.Tensor<
        f32
        0.6
      >

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.accuracy(y_true, y_pred, normalize: false)
      #Nx.Tensor<
        u32
        6
      >

      iex> y_true = Nx.tensor([[0, 1, 1], [0, 1, 0]], type: :u32)
      iex> y_pred = Nx.tensor([[0, 1, 0], [1, 1, 0]], type: :u32)
      iex> Scholar.Metrics.Classification.accuracy(y_true, y_pred, axes: [1])
      #Nx.Tensor<
        f32[2]
        [0.6666667, 0.6666667]
      >
  """
  deftransform accuracy(y_true, y_pred, opts \\ []) do
    accuracy_n(y_true, y_pred, NimbleOptions.validate!(opts, @accuracy_schema))
  end

  defnp accuracy_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)

    case opts[:normalize] do
      true ->
        Nx.mean(y_pred == y_true, axes: opts[:axes])

      false ->
        Nx.sum(y_pred == y_true, axes: opts[:axes])
    end
  end

  @doc ~S"""
  Computes the precision of the given predictions with respect to
  the given targets for binary classification problems.

  If the sum of true positives and false positives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@axes_schema)}

  ## Examples

      iex> Scholar.Metrics.Classification.binary_precision(Nx.tensor([0, 1, 1, 1]), Nx.tensor([1, 0, 1, 1]))
      #Nx.Tensor<
        f32
        0.6666667
      >
  """
  deftransform binary_precision(y_true, y_pred, opts \\ []) do
    binary_precision_n(y_true, y_pred, NimbleOptions.validate!(opts, @axes_schema))
  end

  defnp binary_precision_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)

    true_positives = binary_true_positives(y_true, y_pred, opts[:axes])
    false_positives = binary_false_positives(y_true, y_pred, opts[:axes])

    safe_division(true_positives, true_positives + false_positives)
  end

  @doc """
  Computes the precision of the given predictions with respect to
  the given targets for multi-class classification problems.

  If the sum of true positives and false positives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@general_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.precision(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 1.0, 0.25]
      >
  """
  deftransform precision(y_true, y_pred, opts \\ []) do
    precision_n(y_true, y_pred, NimbleOptions.validate!(opts, @general_schema))
  end

  defnp precision_n(y_true, y_pred, opts) do
    cm = confusion_matrix_n(y_true, y_pred, Nx.u32(1), opts)
    true_positives = Nx.take_diagonal(cm)
    false_positives = Nx.sum(cm, axes: [-2]) - true_positives

    safe_division(true_positives, true_positives + false_positives)
  end

  @doc """
  Computes the recall of the given predictions with respect to
  the given targets for binary classification problems.

  If the sum of true positives and false negatives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@axes_schema)}

  ## Examples

      iex> Scholar.Metrics.Classification.binary_recall(Nx.tensor([0, 1, 1, 1]), Nx.tensor([1, 0, 1, 1]))
      #Nx.Tensor<
        f32
        0.6666667
      >
  """
  deftransform binary_recall(y_true, y_pred, opts \\ []) do
    binary_recall_n(y_true, y_pred, NimbleOptions.validate!(opts, @axes_schema))
  end

  defnp binary_recall_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)

    true_positives = binary_true_positives(y_true, y_pred, opts[:axes])
    false_negatives = binary_false_negatives(y_true, y_pred, opts[:axes])

    safe_division(true_positives, false_negatives + true_positives)
  end

  @doc """
  Computes the recall of the given predictions with respect to
  the given targets for multi-class classification problems.

  If the sum of true positives and false negatives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@general_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.recall(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.5, 1.0]
      >
  """
  deftransform recall(y_true, y_pred, opts \\ []) do
    recall_n(y_true, y_pred, NimbleOptions.validate!(opts, @general_schema))
  end

  defnp recall_n(y_true, y_pred, opts) do
    cm = confusion_matrix_n(y_true, y_pred, Nx.u32(1), opts)
    true_positive = Nx.take_diagonal(cm)
    false_negative = Nx.sum(cm, axes: [-1]) - true_positive

    safe_division(true_positive, true_positive + false_negative)
  end

  defnp binary_true_positives(y_true, y_pred, axes) do
    Nx.sum(y_pred == y_true and y_pred == 1, axes: axes)
  end

  defnp binary_false_negatives(y_true, y_pred, axes) do
    Nx.sum(y_pred != y_true and y_pred == 0, axes: axes)
  end

  defnp binary_true_negatives(y_true, y_pred, axes) do
    Nx.sum(y_pred == y_true and y_pred == 0, axes: axes)
  end

  defnp binary_false_positives(y_true, y_pred, axes) do
    Nx.sum(y_pred != y_true and y_pred == 1, axes: axes)
  end

  @doc """
  Computes the sensitivity of the given predictions with respect
  to the given targets for binary classification problems.

  ## Options

  #{NimbleOptions.docs(@axes_schema)}

  ## Examples

      iex> Scholar.Metrics.Classification.binary_sensitivity(Nx.tensor([0, 1, 1, 1]), Nx.tensor([1, 0, 1, 1]))
      #Nx.Tensor<
        f32
        0.6666667
      >
  """
  deftransform binary_sensitivity(y_true, y_pred, opts \\ []) do
    binary_sensitivity_n(y_true, y_pred, NimbleOptions.validate!(opts, @axes_schema))
  end

  defnp binary_sensitivity_n(y_true, y_pred, opts) do
    binary_recall_n(y_true, y_pred, opts)
  end

  @doc """
  Computes the sensitivity of the given predictions with respect
  to the given targets for multi-class classification problems.

  ## Options

  #{NimbleOptions.docs(@general_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.sensitivity(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.5, 1.0]
      >
  """
  deftransform sensitivity(y_true, y_pred, opts \\ []) do
    sensitivity_n(y_true, y_pred, NimbleOptions.validate!(opts, @general_schema))
  end

  defnp sensitivity_n(y_true, y_pred, opts) do
    recall_n(y_true, y_pred, opts)
  end

  @doc """
  Computes the specificity of the given predictions with respect
  to the given targets for binary classification problems.

  If the sum of true negatives and false positives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@axes_schema)}

  ## Examples

      iex> Scholar.Metrics.Classification.binary_specificity(Nx.tensor([0, 1, 1, 1]), Nx.tensor([1, 0, 1, 1]))
      #Nx.Tensor<
        f32
        0.0
      >
  """
  deftransform binary_specificity(y_true, y_pred, opts \\ []) do
    binary_specificity_n(y_true, y_pred, NimbleOptions.validate!(opts, @axes_schema))
  end

  defnp binary_specificity_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)

    true_negatives = binary_true_negatives(y_true, y_pred, opts[:axes])
    false_positives = binary_false_positives(y_true, y_pred, opts[:axes])

    safe_division(true_negatives, false_positives + true_negatives)
  end

  @doc """
  Computes the specificity of the given predictions with respect
  to the given targets for multi-class classification problems.

  If the sum of true negatives and false positives is 0, then the
  result is 0 to avoid zero division.

  ## Options

  #{NimbleOptions.docs(@general_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.specificity(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.85714287, 1.0, 0.6666667]
      >
  """
  deftransform specificity(y_true, y_pred, opts \\ []) do
    specificity_n(y_true, y_pred, NimbleOptions.validate!(opts, @general_schema))
  end

  defnp specificity_n(y_true, y_pred, opts) do
    cm = confusion_matrix_n(y_true, y_pred, Nx.u32(1), opts)
    true_positive = Nx.take_diagonal(cm)
    false_positive = Nx.sum(cm, axes: [-2]) - true_positive
    false_negative = Nx.sum(cm, axes: [-1]) - true_positive
    total = Nx.new_axis(Nx.sum(cm, axes: [-2, -1]), -1)
    true_negative = total - (false_negative + false_positive + true_positive)

    safe_division(true_negative, false_positive + true_negative)
  end

  @doc """
  Calculates the confusion matrix given tensors which represent
  the expected (`y_true`) and predicted (`y_pred`) classes.

  The result has shape `{num_classes, num_classes}`, where rows are
  the true classes and columns are the predicted classes. When `:axes`
  is given, the remaining axes are batch axes and the result has shape
  `batch_shape ++ {num_classes, num_classes}`.

  ## Options

  #{NimbleOptions.docs(@confusion_matrix_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1, 2, 2], type: :u32)
      iex> y_pred = Nx.tensor([0, 1, 0, 2, 2, 2], type: :u32)
      iex> Scholar.Metrics.Classification.confusion_matrix(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        u32[3][3]
        [
          [1, 1, 0],
          [1, 0, 1],
          [0, 0, 2]
        ]
      >

      iex> y_true = Nx.tensor([0, 0, 1, 1, 2, 2], type: :u64)
      iex> y_pred = Nx.tensor([0, 1, 0, 2, 2, 2], type: :u64)
      iex> sample_weights = [2, 5, 1, 1.5, 2, 8]
      iex> Scholar.Metrics.Classification.confusion_matrix(y_true, y_pred, num_classes: 3, sample_weights: sample_weights, normalize: :predicted)
      #Nx.Tensor<
        f32[3][3]
        [
          [0.6666667, 1.0, 0.0],
          [0.33333334, 0.0, 0.13043478],
          [0.0, 0.0, 0.8695652]
        ]
      >

      iex> y_true = Nx.tensor([[0, 0, 1], [1, 1, 0]], type: :u32)
      iex> y_pred = Nx.tensor([[0, 1, 1], [1, 0, 0]], type: :u32)
      iex> Scholar.Metrics.Classification.confusion_matrix(y_true, y_pred, num_classes: 2, axes: [1])
      #Nx.Tensor<
        u32[2][2][2]
        [
          [
            [1, 1],
            [0, 1]
          ],
          [
            [1, 0],
            [1, 1]
          ]
        ]
      >
  """
  deftransform confusion_matrix(y_true, y_pred, opts \\ []) do
    opts = NimbleOptions.validate!(opts, @confusion_matrix_schema)
    weights = validate_sample_weights(opts[:sample_weights], y_true, Nx.u32(1))
    confusion_matrix_n(y_true, y_pred, weights, opts)
  end

  defnp confusion_matrix_n(y_true, y_pred, weights, opts) do
    assert_same_shape!(y_true, y_pred)
    num_classes = check_num_classes(opts[:num_classes])

    weights = Nx.broadcast(weights, y_true)
    {y_true, batch_shape} = flatten_batch(y_true, opts[:axes])
    {y_pred, _} = flatten_batch(y_pred, opts[:axes])
    {weights, _} = flatten_batch(weights, opts[:axes])

    {batch_size, num_samples} = Nx.shape(y_true)
    batch_index = Nx.iota({batch_size, num_samples}, axis: 0)

    indices =
      Nx.stack([batch_index, y_true, y_pred], axis: -1)
      |> Nx.reshape({batch_size * num_samples, 3})

    updates = Nx.reshape(Nx.u32(1) * weights, {batch_size * num_samples})
    zeros = Nx.broadcast(Nx.u32(0), {batch_size, num_classes, num_classes})

    cm =
      zeros
      |> Nx.indexed_add(indices, updates)
      |> Nx.reshape(append_shape(batch_shape, {num_classes, num_classes}))

    case opts[:normalize] do
      true ->
        cm / Nx.sum(cm, axes: [-1], keep_axes: true)

      :predicted ->
        cm / Nx.sum(cm, axes: [-2], keep_axes: true)

      :all ->
        cm / Nx.sum(cm, axes: [-2, -1], keep_axes: true)

      _ ->
        cm
    end
  end

  # Moves the reduction axes to the end and flattens them, as well
  # as the batch axes, returning a `{batch_size, num_samples}` tensor
  # and the original batch shape.
  deftransformp flatten_batch(tensor, axes) do
    shape = Nx.shape(tensor)
    rank = tuple_size(shape)
    all_axes = Enum.to_list(0..(rank - 1)//1)
    axes = if axes == nil, do: all_axes, else: normalize_axes(axes, rank)
    batch_axes = all_axes -- axes

    batch_shape = List.to_tuple(Enum.map(batch_axes, &elem(shape, &1)))
    batch_size = Enum.reduce(batch_axes, 1, &(elem(shape, &1) * &2))
    num_samples = Enum.reduce(axes, 1, &(elem(shape, &1) * &2))

    tensor =
      tensor
      |> Nx.transpose(axes: batch_axes ++ axes)
      |> Nx.reshape({batch_size, num_samples})

    {tensor, batch_shape}
  end

  deftransformp append_shape(shape, suffix) do
    List.to_tuple(Tuple.to_list(shape) ++ Tuple.to_list(suffix))
  end

  defp normalize_axes(axes, rank) do
    axes =
      Enum.map(axes, fn axis ->
        normalized = if is_integer(axis) and axis < 0, do: axis + rank, else: axis

        if not is_integer(normalized) or normalized < 0 or normalized >= rank do
          raise ArgumentError, "given axis (#{inspect(axis)}) invalid for tensor of rank #{rank}"
        end

        normalized
      end)

    if Enum.uniq(axes) != axes do
      raise ArgumentError, "axes #{inspect(axes)} must be unique"
    end

    axes
  end

  defp validate_sample_weights(nil, _y_true, default), do: default

  defp validate_sample_weights(weights, y_true, _default) do
    weights = if is_list(weights), do: Nx.tensor(weights), else: weights
    shape = Nx.shape(y_true)

    if Nx.shape(weights) not in [{}, shape] do
      raise ArgumentError,
            "expected sample weights to be a scalar or to have the same shape as the " <>
              "targets #{inspect(shape)}, got: #{inspect(Nx.shape(weights))}"
    end

    weights
  end

  @doc """
  Computes the balanced accuracy score for multi-class classification

  ## Options

  #{NimbleOptions.docs(@balanced_accuracy_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 2, 0, 1, 2], type: :u64)
      iex> y_pred = Nx.tensor([0, 2, 1, 0, 0, 1], type: :u64)
      iex> Scholar.Metrics.Classification.balanced_accuracy_score(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32
        0.33333334
      >
      iex> y_true = Nx.tensor([0, 1, 2, 0, 1, 2], type: :u64)
      iex> y_pred = Nx.tensor([0, 2, 1, 0, 0, 1], type: :u64)
      iex> sample_weights = [1, 1, 1, 2, 2, 2]
      iex> Scholar.Metrics.Classification.balanced_accuracy_score(y_true, y_pred, num_classes: 3, sample_weights: sample_weights, adjusted: true)
      #Nx.Tensor<
        f32
        0.0
      >
  """
  deftransform balanced_accuracy_score(y_true, y_pred, opts \\ []) do
    opts = NimbleOptions.validate!(opts, @balanced_accuracy_schema)
    {weights, opts} = Keyword.pop(opts, :sample_weights)
    weights = validate_sample_weights(weights, y_true, Nx.u32(1))
    balanced_accuracy_score_n(y_true, y_pred, weights, opts)
  end

  defnp balanced_accuracy_score_n(y_true, y_pred, weights, opts) do
    cm = confusion_matrix_n(y_true, y_pred, weights, opts)

    per_class = Nx.take_diagonal(cm)
    sums = Nx.sum(cm, axes: [-1])
    num_zeros = Nx.sum(sums == 0, axes: [-1])
    per_class = per_class / Nx.select(sums == 0, Nx.f32(1), sums)
    score = Nx.sum(per_class, axes: [-1]) / (opts[:num_classes] - num_zeros)

    if opts[:adjusted] do
      num_classes = opts[:num_classes] - num_zeros
      chance = 1 / num_classes
      (score - chance) / (1 - chance)
    else
      score
    end
  end

  @doc """
  Calculates F-beta score given tensors which represent
  the expected (`y_true`) and predicted (`y_pred`) classes.

  If all examples are true negatives, then the result is 0 to
  avoid zero division.

  #{~S'''
  $$F_\beta = (1 + \beta^2) \cdot \frac{\mathrm{precision} \cdot \mathrm{recall}}{(\beta^2 \cdot \mathrm{precision}) + \mathrm{recall}}$$
  '''}

  ## Options

  #{NimbleOptions.docs(@fbeta_score_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.u32(1), num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.6666667, 0.4]
      >
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.u32(2), num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.5555556, 0.625]
      >
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.f32(0.5), num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.8333333, 0.29411766]
      >
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.u32(2), num_classes: 3, average: :macro)
      #Nx.Tensor<
        f32
        0.6157408
      >
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.u32(2), num_classes: 3, average: :weighted)
      #Nx.Tensor<
        f32
        0.59583336
      >
      iex> Scholar.Metrics.Classification.fbeta_score(y_true, y_pred, Nx.f32(0.5), num_classes: 3, average: :micro)
      #Nx.Tensor<
        f32
        0.6
      >
      iex> Scholar.Metrics.Classification.fbeta_score(Nx.tensor([1, 0, 1, 0]), Nx.tensor([0, 1, 0, 1]), Nx.tensor(0.5), num_classes: 2, average: :none)
      #Nx.Tensor<
        f32[2]
        [0.0, 0.0]
      >
      iex> Scholar.Metrics.Classification.fbeta_score(Nx.tensor([1, 0, 1, 0]), Nx.tensor([0, 1, 0, 1]), 0.5, num_classes: 2, average: :none)
      #Nx.Tensor<
        f32[2]
        [0.0, 0.0]
      >
  """
  deftransform fbeta_score(y_true, y_pred, beta, opts \\ []) do
    fbeta_score_n(y_true, y_pred, beta, NimbleOptions.validate!(opts, @fbeta_score_schema))
  end

  defnp fbeta_score_n(y_true, y_pred, beta, opts) do
    {_precision, _recall, per_class_fscore, _support} =
      precision_recall_fscore_support_n(y_true, y_pred, beta, opts)

    per_class_fscore
  end

  defnp fbeta_score_v(confusion_matrix, average) do
    true_positive = Nx.take_diagonal(confusion_matrix)
    false_positive = Nx.sum(confusion_matrix, axes: [-2]) - true_positive
    false_negative = Nx.sum(confusion_matrix, axes: [-1]) - true_positive

    case average do
      :micro ->
        true_positive = Nx.sum(true_positive, axes: [-1])
        false_positive = Nx.sum(false_positive, axes: [-1])
        false_negative = Nx.sum(false_negative, axes: [-1])

        {true_positive, false_positive, false_negative}

      _ ->
        {true_positive, false_positive, false_negative}
    end
  end

  @doc """
  Calculates precision, recall, F-score and support for each
  class. It also supports a `beta` argument which weights
  recall more than precision by it's value.

  ## Options

  #{NimbleOptions.docs(@precision_recall_fscore_support_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.precision_recall_fscore_support(y_true, y_pred, num_classes: 3)
      {Nx.f32([0.6666666865348816, 1.0, 0.25]),
       Nx.f32([0.6666666865348816, 0.5, 1.0]),
       Nx.f32([0.6666666865348816, 0.6666666865348816, 0.4000000059604645]),
       Nx.u32([3, 6, 1])}
      iex> Scholar.Metrics.Classification.precision_recall_fscore_support(y_true, y_pred, num_classes: 3, average: :macro)
      {Nx.f32([0.6666666865348816, 1.0, 0.25]),
       Nx.f32([0.6666666865348816, 0.5, 1.0]),
       Nx.f32(0.5777778029441833),
       Nx.Constants.nan()}
      iex> Scholar.Metrics.Classification.precision_recall_fscore_support(y_true, y_pred, num_classes: 3, average: :weighted)
      {Nx.f32([0.6666666865348816, 1.0, 0.25]),
       Nx.f32([0.6666666865348816, 0.5, 1.0]),
       Nx.f32(0.64),
       Nx.Constants.nan()}
      iex> Scholar.Metrics.Classification.precision_recall_fscore_support(y_true, y_pred, num_classes: 3, average: :micro)
      {Nx.f32(0.6000000238418579),
       Nx.f32(0.6000000238418579),
       Nx.f32(0.6000000238418579),
       Nx.Constants.nan()}

      iex> y_true = Nx.tensor([1, 0, 1, 0], type: :u32)
      iex> y_pred = Nx.tensor([0, 1, 0, 1], type: :u32)
      iex> opts = [beta: 2, num_classes: 2, average: :none]
      iex> Scholar.Metrics.Classification.precision_recall_fscore_support(y_true, y_pred, opts)
      {Nx.f32([0.0, 0.0]),
       Nx.f32([0.0, 0.0]),
       Nx.f32([0.0, 0.0]),
       Nx.u32([2, 2])}
  """
  deftransform precision_recall_fscore_support(y_true, y_pred, opts) do
    opts = NimbleOptions.validate!(opts, @precision_recall_fscore_support_schema)
    {beta, opts} = Keyword.pop(opts, :beta)

    precision_recall_fscore_support_n(
      y_true,
      y_pred,
      beta,
      opts
    )
  end

  defnp precision_recall_fscore_support_n(y_true, y_pred, beta, opts) do
    average = opts[:average]

    confusion_matrix = confusion_matrix_n(y_true, y_pred, Nx.u32(1), opts)
    {true_positive, false_positive, false_negative} = fbeta_score_v(confusion_matrix, average)

    precision = safe_division(true_positive, true_positive + false_positive)
    recall = safe_division(true_positive, true_positive + false_negative)

    per_class_fscore =
      cond do
        # Should only be +Inf
        Nx.is_infinity(beta) ->
          recall

        beta == 0 ->
          precision

        true ->
          beta2 = Nx.pow(beta, 2)
          safe_division((1 + beta2) * precision * recall, beta2 * precision + recall)
      end

    case average do
      :none ->
        support = Nx.sum(confusion_matrix, axes: [-1])

        {precision, recall, per_class_fscore, support}

      :micro ->
        {precision, recall, per_class_fscore, Nx.Constants.nan()}

      :macro ->
        {precision, recall, Nx.mean(per_class_fscore, axes: [-1]), Nx.Constants.nan()}

      :weighted ->
        support = Nx.sum(confusion_matrix, axes: [-1])

        per_class_fscore =
          Nx.sum(per_class_fscore * support, axes: [-1])
          |> safe_division(Nx.sum(support, axes: [-1]))

        {precision, recall, per_class_fscore, Nx.Constants.nan()}
    end
  end

  @doc """
  Calculates F1 score given tensors which represent
  the expected (`y_true`) and predicted (`y_pred`) classes.

  If all examples are true negatives, then the result is 0 to
  avoid zero division.

  ## Options

  #{NimbleOptions.docs(@f1_score_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 1, 1, 0, 2, 1, 0, 1], type: :u32)
      iex> y_pred = Nx.tensor([0, 2, 1, 1, 2, 2, 2, 0, 0, 1], type: :u32)
      iex> Scholar.Metrics.Classification.f1_score(y_true, y_pred, num_classes: 3)
      #Nx.Tensor<
        f32[3]
        [0.6666667, 0.6666667, 0.4]
      >
      iex> Scholar.Metrics.Classification.f1_score(y_true, y_pred, num_classes: 3, average: :macro)
      #Nx.Tensor<
        f32
        0.5777778
      >
      iex> Scholar.Metrics.Classification.f1_score(y_true, y_pred, num_classes: 3, average: :weighted)
      #Nx.Tensor<
        f32
        0.64
      >
      iex> Scholar.Metrics.Classification.f1_score(y_true, y_pred, num_classes: 3, average: :micro)
      #Nx.Tensor<
        f32
        0.6
      >
      iex> Scholar.Metrics.Classification.f1_score(Nx.tensor([1, 0, 1, 0]), Nx.tensor([0, 1, 0, 1]), num_classes: 2, average: :none)
      #Nx.Tensor<
        f32[2]
        [0.0, 0.0]
      >
  """
  deftransform f1_score(y_true, y_pred, opts \\ []) do
    fbeta_score_n(y_true, y_pred, 1, NimbleOptions.validate!(opts, @f1_score_schema))
  end

  @doc """
  Zero-one classification loss.

  ## Options

  #{NimbleOptions.docs(@zero_one_loss_schema)}

  # Examples

      iex> y_pred = Nx.tensor([1, 2, 3, 4])
      iex> y_true = Nx.tensor([2, 2, 3, 4])
      iex> Scholar.Metrics.Classification.zero_one_loss(y_true, y_pred)
      #Nx.Tensor<
        f32
        0.25
      >

      iex> y_pred = Nx.tensor([1, 2, 3, 4])
      iex> y_true = Nx.tensor([2, 2, 3, 4])
      iex> Scholar.Metrics.Classification.zero_one_loss(y_true, y_pred, normalize: false)
      #Nx.Tensor<
        u32
        1
      >
  """
  deftransform zero_one_loss(y_true, y_pred, opts \\ []) do
    zero_one_loss_n(y_true, y_pred, NimbleOptions.validate!(opts, @zero_one_loss_schema))
  end

  defnp zero_one_loss_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)

    case opts[:normalize] do
      true ->
        Nx.mean(y_pred != y_true, axes: opts[:axes])

      false ->
        Nx.sum(y_pred != y_true, axes: opts[:axes])
    end
  end

  @doc ~S"""
  Computes area under the curve (AUC) using the trapezoidal rule.

  This is a general function, given points on a curve.

  ## Examples

      iex> y = Nx.tensor([0, 0, 1, 1])
      iex> pred = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(pred)
      iex> {fpr, tpr, _thresholds} = Scholar.Metrics.Classification.roc_curve(y, pred, distinct_value_indices)
      iex> Scholar.Metrics.Classification.auc(fpr, tpr)
      #Nx.Tensor<
        f32
        0.75
      >
  """
  defn auc(x, y) do
    check_shape(x, y)
    dx = Nx.diff(x)

    # 0 means x is neither increasing nor decreasing -> error
    direction =
      cond do
        Nx.all(dx <= 0) -> -1
        Nx.all(dx >= 0) -> 1
        true -> Nx.tensor(:nan, type: to_float_type(y))
      end

    direction * Integrate.trapezoidal(y, x)
  end

  @doc ~S"""
  It's a helper function for `Scholar.Metrics.Classification.roc_curve` and `Scholar.Metrics.Classification.roc_auc_score` functions.
  You should call it and use as follows:

      distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(scores)
      {fpr, tpr, thresholds} = Scholar.Metrics.Classification.roc_curve(y_true, scores, distinct_value_indices, weights)
  """
  def distinct_value_indices(y_score) do
    desc_score_indices = Nx.argsort(y_score, direction: :desc)
    y_score = Nx.take_along_axis(y_score, desc_score_indices)

    distinct_value_indices_mask = Nx.not_equal(y_score[[1..-1//1]], y_score[[0..-2//1]])

    Nx.iota({Nx.size(y_score) - 1})
    |> Nx.add(1)
    |> Nx.multiply(distinct_value_indices_mask)
    |> Nx.subtract(1)
    |> Nx.to_flat_list()
    |> Enum.filter(fn x -> x != -1 end)
    |> Nx.tensor()
  end

  defnp binary_clf_curve(y_true, y_score, distinct_value_indices, sample_weights) do
    check_shape(y_true, y_score)

    desc_score_indices = Nx.argsort(y_score, direction: :desc)
    y_score = Nx.take_along_axis(y_score, desc_score_indices)
    y_true = Nx.take_along_axis(y_true, desc_score_indices)
    weight = Nx.take_along_axis(sample_weights, desc_score_indices)

    threshold_idxs =
      Nx.concatenate([distinct_value_indices, Nx.new_axis(Nx.size(y_true) - 1, -1)], axis: 0)

    tps = Nx.take(Nx.cumulative_sum(y_true * weight, axis: 0), threshold_idxs)

    fps = Nx.take(Nx.cumulative_sum((1 - y_true) * weight, axis: 0), threshold_idxs)

    {fps, tps, Nx.take(y_score, threshold_idxs)}
  end

  @doc ~S"""
  Compute precision-recall pairs for different probability thresholds.

  Note: this implementation is restricted to the binary classification task.

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> scores = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(scores)
      iex> weights = Nx.tensor([1, 1, 2, 2])
      iex> {precision, recall, thresholds} = Scholar.Metrics.Classification.precision_recall_curve(y_true, scores, distinct_value_indices, weights)
      iex> precision
      #Nx.Tensor<
        f32[5]
        [0.6666667, 0.8, 0.6666667, 1.0, 1.0]
      >
      iex> recall
      #Nx.Tensor<
        f32[5]
        [1.0, 1.0, 0.5, 0.5, 0.0]
      >
      iex> thresholds
      #Nx.Tensor<
        f32[4]
        [0.1, 0.35, 0.4, 0.8]
      >
  """
  defn precision_recall_curve(
         y_true,
         probabilities_predicted,
         distinct_value_indices,
         weights \\ 1.0
       ) do
    num_samples = Nx.axis_size(y_true, 0)
    weights = validate_weights(weights, num_samples, type: to_float_type(y_true))

    {fps, tps, thresholds} =
      binary_clf_curve(y_true, probabilities_predicted, distinct_value_indices, weights)

    precision_denominator = Nx.select(tps + fps == 0, 1, tps + fps)
    precision = Nx.select(tps + fps == 0, 1, tps / precision_denominator)

    recall =
      if tps[[-1]] == 0.0,
        do: Nx.broadcast(Nx.tensor(1.0, type: Nx.type(tps)), tps),
        else: tps / tps[[-1]]

    {Nx.concatenate([Nx.reverse(precision), Nx.tensor([1])], axis: 0),
     Nx.concatenate([Nx.reverse(recall), Nx.tensor([0])], axis: 0), Nx.reverse(thresholds)}
  end

  @doc ~S"""
  Compute average precision (AP) from prediction scores.

  AP summarizes a precision-recall curve as the weighted mean of precisions achieved at
  each threshold, with the increase in recall from the previous threshold used as the weight:
  $$ AP = sum_n (R_n - R_{n-1}) P_n $$

  where $ P_n $ and $ R_n $ are the precision and recall at the nth threshold.

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> scores = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(scores)
      iex> weights = Nx.tensor([1, 1, 2, 2])
      iex> ap = Scholar.Metrics.Classification.average_precision_score(y_true, scores, distinct_value_indices, weights)
      iex> ap
      #Nx.Tensor<
        f32
        0.9
      >
  """
  defn average_precision_score(
         y_true,
         probabilities_predicted,
         distinct_value_indices,
         weights \\ 1.0
       ) do
    num_samples = Nx.axis_size(y_true, 0)
    weights = validate_weights(weights, num_samples, type: to_float_type(y_true))

    {precision, recall, _thresholds} =
      precision_recall_curve(y_true, probabilities_predicted, distinct_value_indices, weights)

    -Nx.sum(Nx.diff(recall) * precision[0..-2//1])
  end

  # TODO Implement :drop_intermediate option when dynamic shapes will be available
  @doc ~S"""
  Compute Receiver operating characteristic (ROC).

  Note: this implementation is restricted to the binary classification task.

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> scores = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(scores)
      iex> weights = Nx.tensor([1, 1, 2, 2])
      iex> {fpr, tpr, thresholds} = Scholar.Metrics.Classification.roc_curve(y_true, scores, distinct_value_indices, weights)
      iex> fpr
      #Nx.Tensor<
        f32[5]
        [0.0, 0.0, 0.5, 0.5, 1.0]
      >
      iex> tpr
      #Nx.Tensor<
        f32[5]
        [0.0, 0.5, 0.5, 1.0, 1.0]
      >
      iex> thresholds
      #Nx.Tensor<
        f32[5]
        [1.8, 0.8, 0.4, 0.35, 0.1]
      >
  """
  defn roc_curve(y_true, y_score, distinct_value_indices, weights \\ 1.0) do
    num_samples = Nx.axis_size(y_true, 0)
    weights = validate_weights(weights, num_samples, type: to_float_type(y_true))

    check_shape(y_true, y_score)

    {fps, tps, thresholds_unpadded} =
      binary_clf_curve(y_true, y_score, distinct_value_indices, weights)

    tpr = Nx.broadcast(Nx.tensor(0, type: Nx.type(tps)), {Nx.size(tps) + 1})
    fpr = Nx.broadcast(Nx.tensor(0, type: Nx.type(fps)), {Nx.size(fps) + 1})
    thresholds = Nx.broadcast(thresholds_unpadded[[0]] + 1, {Nx.size(thresholds_unpadded) + 1})

    tpr = Nx.put_slice(tpr, [1], tps)
    fpr = Nx.put_slice(fpr, [1], fps)
    thresholds = Nx.put_slice(thresholds, [1], thresholds_unpadded)

    tpr = tpr / tpr[[-1]]
    fpr = fpr / fpr[[-1]]

    {fpr, tpr, thresholds}
  end

  @doc ~S"""
  Compute Area Under the Receiver Operating Characteristic Curve (ROC AUC) from prediction scores.

  Note: this implementation is restricted to the binary classification task.

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> scores = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(scores)
      iex> weights = Nx.tensor([1, 1, 2, 2])
      iex> Scholar.Metrics.Classification.roc_auc_score(y_true, scores, distinct_value_indices, weights)
      #Nx.Tensor<
        f32
        0.75
      >
  """
  defn roc_auc_score(y_true, y_score, distinct_value_indices, weights \\ 1.0) do
    num_samples = Nx.axis_size(y_true, 0)
    weights = validate_weights(weights, num_samples, type: to_float_type(y_true))
    {fpr, tpr, _} = roc_curve(y_true, y_score, distinct_value_indices, weights)
    auc(fpr, tpr)
  end

  @doc """
  Compute the Brier score loss.

  The smaller the Brier score loss, the better, hence the naming with "loss".
  The Brier score measures the mean squared difference between the predicted
  probability and the actual outcome. The Brier score always
  takes on a value between zero and one, since this is the largest
  possible difference between a predicted probability (which must be
  between zero and one) and the actual outcome (which can take on values
  of only 0 and 1). It can be decomposed as the sum of refinement loss and
  calibration loss. If predicted probabilities are not in the interval
  [0, 1], they will be clipped.

  The Brier score is appropriate only for binary outcomes.

  ## Options

  #{NimbleOptions.docs(@brier_score_loss_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 1, 0])
      iex> y_prob = Nx.tensor([0.1, 0.9, 0.8, 0.3])
      iex> Scholar.Metrics.Classification.brier_score_loss(y_true, y_prob)
      #Nx.Tensor<
        f32
        0.0375
      >
  """
  deftransform brier_score_loss(y_true, y_prob, opts \\ []) do
    opts = NimbleOptions.validate!(opts, @brier_score_loss_schema)
    {pos_label, opts} = Keyword.pop!(opts, :pos_label)
    {weights, opts} = Keyword.pop!(opts, :sample_weights)
    weights = validate_sample_weights(weights, y_true, 1.0)
    brier_score_loss_n(y_true, y_prob, weights, pos_label, opts)
  end

  defnp brier_score_loss_n(y_true, y_prob, weights, pos_label, opts) do
    assert_same_shape!(y_true, y_prob)
    y_prob = Nx.clip(y_prob, 0.0, 1.0)
    weights = Nx.broadcast(Nx.as_type(weights, to_float_type(y_true)), y_true)
    y_true = y_true == pos_label
    Nx.weighted_mean((y_true - y_prob) ** 2, weights, axes: opts[:axes])
  end

  @doc """
  Compute Cohen's kappa: a statistic that measures inter-annotator agreement.

  ## Options

  #{NimbleOptions.docs(@cohen_kappa_schema)}

  ## Examples

      iex> y1 = Nx.tensor([0, 1, 1, 0, 1, 2])
      iex> y2 = Nx.tensor([0, 2, 1, 0, 0, 1])
      iex> Scholar.Metrics.Classification.cohen_kappa_score(y1, y2, num_classes: 3)
      #Nx.Tensor<
        f32
        0.21739131
      >

      iex> y1 = Nx.tensor([0, 1, 1, 0, 1, 2])
      iex> y2 = Nx.tensor([0, 2, 1, 0, 0, 1])
      iex> Scholar.Metrics.Classification.cohen_kappa_score(y1, y2, num_classes: 3, weighting_type: :linear)
      #Nx.Tensor<
        f32
        0.3571428
      >
  """
  deftransform cohen_kappa_score(y1, y2, opts \\ []) do
    opts = NimbleOptions.validate!(opts, @cohen_kappa_schema)
    {weights, opts} = Keyword.pop(opts, :weights)
    weights = validate_sample_weights(weights, y1, Nx.u32(1))
    cohen_kappa_score_n(y1, y2, weights, opts)
  end

  defnp cohen_kappa_score_n(y1, y2, weights, opts) do
    num_classes = opts[:num_classes]
    cm = confusion_matrix_n(y1, y2, weights, opts)
    sum0 = Nx.sum(cm, axes: [-2])
    sum1 = Nx.sum(cm, axes: [-1])

    total = Nx.sum(sum0, axes: [-1]) |> Nx.new_axis(-1) |> Nx.new_axis(-1)
    expected = Nx.new_axis(sum0, -1) * Nx.new_axis(sum1, -2) / total

    weights_matrix =
      case opts[:weighting_type] do
        nil ->
          1 - Nx.eye(num_classes)

        :linear ->
          wm = Nx.tile(Nx.iota({num_classes}), [num_classes, 1])
          Nx.abs(wm - Nx.transpose(wm))

        :quadratic ->
          wm = Nx.tile(Nx.iota({num_classes}), [num_classes, 1])
          (wm - Nx.transpose(wm)) ** 2
      end

    1 -
      Nx.sum(weights_matrix * cm, axes: [-2, -1]) /
        Nx.sum(weights_matrix * expected, axes: [-2, -1])
  end

  @doc """
  Computes the log loss, aka logistic loss or cross-entropy loss.

  The log-loss is a measure of how well a forecaster performs, with smaller
  values being better. For each sample, a forecaster outputs a probability for
  each class, from which the log loss is computed by averaging the negative log
  of the probability forecasted for the true class over a number of samples.

  `y_true` should be a tensor of shape `{num_samples}` containing values
  between 0 and num_classes - 1 (inclusive).
  `y_prob` should be a tensor of shape `{num_samples, num_classes}` containing
  predicted probability distributions over classes for each sample.

  More generally, `y_prob` must have the shape of `y_true` with an additional
  trailing axis of size `num_classes`. The `:axes` option refers to the axes
  of `y_true`.

  ## Options

  #{NimbleOptions.docs(@log_loss_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> y_prob = Nx.tensor([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.01, 0.99]])
      iex> Scholar.Metrics.Classification.log_loss(y_true, y_prob, num_classes: 2)
      #Nx.Tensor<
        f32
        0.17380734
      >
      iex> Scholar.Metrics.Classification.log_loss(y_true, y_prob, num_classes: 2, normalize: false)
      #Nx.Tensor<
        f32
        0.69522935
      >
      iex> weights = Nx.tensor([0.7, 2.3, 1.3, 0.34])
      iex(361)> Scholar.Metrics.Classification.log_loss(y_true, y_prob, num_classes: 2, sample_weights: weights)
      #Nx.Tensor<
        f32
        0.22717178
      >
  """
  deftransform log_loss(y_true, y_prob, opts \\ []) do
    opts = NimbleOptions.validate!(opts, @log_loss_schema)
    {weights, opts} = Keyword.pop!(opts, :sample_weights)
    weights = validate_sample_weights(weights, y_true, 1.0)
    log_loss_n(y_true, y_prob, weights, opts)
  end

  defnp log_loss_n(y_true, y_prob, weights, opts) do
    num_classes = opts[:num_classes]
    check_probabilities_shape(y_true, y_prob, num_classes)
    weights = Nx.broadcast(Nx.as_type(weights, to_float_type(y_prob)), y_true)

    y_one_hot = Nx.new_axis(y_true, -1) == Nx.iota({num_classes})
    y_prob = Nx.clip(y_prob, 0, 1)

    sample_loss =
      Nx.multiply(y_one_hot, y_prob)
      |> Nx.sum(axes: [-1])
      |> Nx.log()
      |> Nx.negate()

    if opts[:normalize] do
      Nx.weighted_mean(sample_loss, weights, axes: opts[:axes])
    else
      Nx.multiply(sample_loss, weights)
      |> Nx.sum(axes: opts[:axes])
    end
  end

  deftransformp check_probabilities_shape(y_true, y_prob, num_classes) do
    true_shape = Nx.shape(y_true)
    prob_shape = Nx.shape(y_prob)
    rank = tuple_size(true_shape)

    if tuple_size(prob_shape) != rank + 1 or
         Tuple.delete_at(prob_shape, rank) != true_shape do
      raise ArgumentError,
            "expected y_prob to have the shape of y_true plus a trailing class axis, " <>
              "got y_true with shape #{inspect(true_shape)} and y_prob with shape #{inspect(prob_shape)}"
    end

    if elem(prob_shape, rank) != num_classes do
      raise ArgumentError,
            "num_classes must be equal to the last axis size of y_prob, " <>
              "got #{num_classes} != #{elem(prob_shape, rank)}"
    end
  end

  @doc """
  Top-k Accuracy classification score.

  This metric computes the number of times where the correct label is
  among the top k labels predicted (ranked by predicted scores).

  For binary task assumed that y_score have values from 0 to 1.

  For multi-class tasks, `y_score` must have the shape of `y_true` with an
  additional trailing axis of size `num_classes`. For binary tasks, `y_score`
  must have the same shape as `y_true`. The `:axes` option refers to the
  axes of `y_true`.

  ## Options

  #{NimbleOptions.docs(@top_k_accuracy_score_schema)}

  ## Examples

      iex> y_true = Nx.tensor([0, 1, 2, 2, 0])
      iex> y_score = Nx.tensor([[0.5, 0.2, 0.1], [0.3, 0.4, 0.5], [0.4, 0.3, 0.2], [0.1, 0.3, 0.6], [0.9, 0.1, 0.0]])
      iex> Scholar.Metrics.Classification.top_k_accuracy_score(y_true, y_score, k: 2, num_classes: 3)
      #Nx.Tensor<
        f32
        0.8
      >

      iex> y_true = Nx.tensor([0, 1, 2, 2, 0])
      iex> y_score = Nx.tensor([[0.5, 0.2, 0.1], [0.3, 0.4, 0.5], [0.4, 0.3, 0.2], [0.1, 0.3, 0.6], [0.9, 0.1, 0.0]])
      iex> Scholar.Metrics.Classification.top_k_accuracy_score(y_true, y_score, k: 2, num_classes: 3, normalize: false)
      #Nx.Tensor<
        u32
        4
      >

      iex> y_true = Nx.tensor([0, 1, 0, 1, 0])
      iex> y_score = Nx.tensor([0.55, 0.3, 0.1, -0.2, 0.99])
      iex> Scholar.Metrics.Classification.top_k_accuracy_score(y_true, y_score, k: 1, num_classes: 2)
      #Nx.Tensor<
        f32
        0.2
      >
  """
  deftransform top_k_accuracy_score(y_true, y_prob, opts \\ []) do
    top_k_accuracy_score_n(
      y_true,
      y_prob,
      NimbleOptions.validate!(opts, @top_k_accuracy_score_schema)
    )
  end

  defnp top_k_accuracy_score_n(y_true, y_score, opts) do
    k = opts[:k]
    num_classes = opts[:num_classes]

    hits =
      case num_classes do
        1 ->
          raise ArgumentError, "num_classes must be greater than 1"

        2 ->
          if k == 1 do
            assert_same_shape!(y_true, y_score)
            threshold = 0.5
            y_pred = y_score > threshold
            y_pred == y_true
          else
            Nx.broadcast(Nx.u8(1), y_true)
          end

        _ ->
          check_probabilities_shape(y_true, y_score, num_classes)
          sorted_pred = Nx.argsort(y_score, axis: -1, direction: :desc)
          top_k = Nx.slice_along_axis(sorted_pred, 0, k, axis: -1)
          Nx.any(Nx.new_axis(y_true, -1) == top_k, axes: [-1])
      end

    case opts[:normalize] do
      true -> Nx.mean(hits, axes: opts[:axes])
      false -> Nx.sum(hits, axes: opts[:axes])
    end
  end

  deftransformp check_num_classes(num_classes) do
    num_classes || raise ArgumentError, "missing option :num_classes"
  end

  defnp safe_division(nominator, denominator) do
    is_zero? = denominator == 0
    nominator = Nx.select(is_zero?, 0, nominator)
    denominator = Nx.select(is_zero?, 1, denominator)
    nominator / denominator
  end

  defnp check_shape(y_true, y_pred) do
    assert_rank!(y_true, 1)
    assert_same_shape!(y_true, y_pred)
  end

  @doc """
  Matthews Correlation Coefficient (MCC) provides a measure of the quality of binary classifications.

  It returns a value between -1 and 1 where 1 represents a perfect prediction, 0 represents no better
  than random prediction, and -1 indicates total disagreement between prediction and observation.

  ## Options

  #{NimbleOptions.docs(@axes_schema)}

  ## Examples

      iex> y_true = Nx.tensor([1, 0, 1, 0, 1])
      iex> y_pred = Nx.tensor([1, 0, 1, 1, 1])
      iex> Scholar.Metrics.Classification.mcc(y_true, y_pred)
      #Nx.Tensor<
        f32
        0.6123724
      >

      iex> y_true = Nx.tensor([[1, 0, 1, 0], [1, 1, 0, 0]])
      iex> y_pred = Nx.tensor([[1, 0, 1, 0], [0, 0, 1, 1]])
      iex> Scholar.Metrics.Classification.mcc(y_true, y_pred, axes: [1])
      #Nx.Tensor<
        f32[2]
        [1.0, -1.0]
      >
  """
  deftransform mcc(y_true, y_pred, opts \\ []) do
    mcc_n(y_true, y_pred, NimbleOptions.validate!(opts, @axes_schema))
  end

  defnp mcc_n(y_true, y_pred, opts) do
    assert_same_shape!(y_true, y_pred)
    axes = opts[:axes]
    # Convert to float before multiplying to avoid unsigned underflow and overflow
    true_positives = Nx.as_type(binary_true_positives(y_true, y_pred, axes), :f32)
    true_negatives = Nx.as_type(binary_true_negatives(y_true, y_pred, axes), :f32)
    false_positives = Nx.as_type(binary_false_positives(y_true, y_pred, axes), :f32)
    false_negatives = Nx.as_type(binary_false_negatives(y_true, y_pred, axes), :f32)

    mcc_numerator = true_positives * true_negatives - false_positives * false_negatives

    mcc_denominator =
      Nx.sqrt(
        (true_positives + false_positives) *
          (true_positives + false_negatives) *
          (true_negatives + false_positives) *
          (true_negatives + false_negatives)
      )

    Nx.select(
      true_positives == 0 and true_negatives == 0,
      -1.0,
      safe_division(mcc_numerator, mcc_denominator)
    )
  end

  @doc """
  Compute error rates for different probability thresholds (DET).

  Note: This metric is used for evaluation of ranking and error tradeoffs of
  a binary classification task.

  ## Examples

      iex> y_true = Nx.tensor([0, 0, 1, 1])
      iex> y_score = Nx.tensor([0.1, 0.4, 0.35, 0.8])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(y_score)
      iex> {fpr, fnr, thresholds} = Scholar.Metrics.Classification.det_curve(y_true, y_score, distinct_value_indices)
      iex> fpr
      #Nx.Tensor<
        f32[4]
        [1.0, 0.5, 0.5, 0.0]
      >
      iex> fnr
      #Nx.Tensor<
        f32[4]
        [0.0, 0.0, 0.5, 0.5]
      >
      iex> thresholds
      #Nx.Tensor<
        f32[4]
        [0.1, 0.35, 0.4, 0.8]
      >

      iex> y_true = Nx.tensor([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1])
      iex> y_score = Nx.tensor([0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4, 0.5, 0.5, 0.6, 0.7, 0.7, 0.8, 0.9])
      iex> distinct_value_indices = Scholar.Metrics.Classification.distinct_value_indices(y_score)
      iex> {fpr, fnr, thresholds} = Scholar.Metrics.Classification.det_curve(y_true, y_score, distinct_value_indices)
      iex> fpr
      #Nx.Tensor<
        f32[9]
        [1.0, 0.6666667, 0.6666667, 0.6666667, 0.33333334, 0.33333334, 0.16666667, 0.16666667, 0.0]
      >
      iex> fnr
      #Nx.Tensor<
        f32[9]
        [0.0, 0.0, 0.22222222, 0.44444445, 0.44444445, 0.6666667, 0.6666667, 0.8888889, 0.8888889]
      >
      iex> thresholds
      #Nx.Tensor<
        f32[9]
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
      >
  """
  defn det_curve(y_true, y_score, distinct_value_indices, weights \\ 1.0) do
    num_samples = Nx.axis_size(y_true, 0)

    weights = validate_weights(weights, num_samples, type: to_float_type(y_true))

    check_shape(y_true, y_score)

    {fps, tps, thresholds} =
      binary_clf_curve(y_true, y_score, distinct_value_indices, weights)

    positive_count = tps[[-1]]
    negative_count = fps[[-1]]

    fns = positive_count - tps

    {Nx.reverse(fps) / negative_count, Nx.reverse(fns) / positive_count, Nx.reverse(thresholds)}
  end
end
