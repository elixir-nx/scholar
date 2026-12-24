defmodule Scholar.Shared do
  @moduledoc false

  # Collection of private helper functions and
  # macros for enforcing shape/type constraints,
  # and doing shape calculations.

  import Nx.Defn
  require Nx

  @doc """
  Asserts `left` has same shape as `right`.
  """
  deftransform assert_same_shape!(left, right) do
    left_shape = Nx.shape(left)
    right_shape = Nx.shape(right)

    unless left_shape == right_shape do
      raise ArgumentError,
            "expected tensor to have shape #{inspect(left_shape)}, got tensor with shape #{inspect(right_shape)}"
    end
  end

  @doc """
  Asserts `tensor` has rank `target_rank`.
  """
  deftransform assert_rank!(tensor, target_rank) do
    rank = Nx.rank(tensor)

    unless rank == target_rank do
      raise ArgumentError,
            "expected tensor to have rank #{target_rank}, got tensor with rank #{rank}"
    end
  end

  @doc """
  Moves the given sample `axes` (all axes if `nil`) to the end and
  flattens them, as well as the remaining batch axes, returning a
  `{batch_size, num_samples}` tensor and the original batch shape.
  """
  deftransform flatten_batch(tensor, axes) do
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

  @doc """
  Appends the `suffix` shape to `shape`.
  """
  deftransform append_shape(shape, suffix) do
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

  @doc """
  Returns the floating type of `tensor`.
  """
  deftransform to_float_type(tensor) do
    tensor |> Nx.type() |> Nx.Type.to_floating()
  end

  @doc """
  Converts `tensor` to the floating type.
  """
  defn to_float(tensor) do
    type = to_float_type(tensor)
    Nx.as_type(tensor, type)
  end

  @doc """
  Returns the floating type for real computations between `left` and `right`.
  """
  deftransform real_float_type(left, right) do
    Nx.Type.merge(to_float_type(left), right |> to_float_type() |> Nx.Type.to_real())
  end

  @doc """
  Converts integer tensors to `:s64`, so that subtracting them neither wraps
  around (unsigned types) nor overflows (narrow types). Other types are kept.
  """
  deftransform widen_integer(tensor) do
    if tensor |> Nx.type() |> Nx.Type.integer?(), do: Nx.as_type(tensor, :s64), else: tensor
  end

  deftransform validate_weights(weights, num_samples, opts \\ []) do
    type = opts[:type]

    cond do
      is_nil(weights) ->
        Nx.tensor(1.0, type: type)

      is_list(weights) and length(weights) == num_samples ->
        Nx.tensor(weights, type: type)

      Nx.is_tensor(weights) and Nx.shape(weights) in [{}, {num_samples}] ->
        weights = Nx.broadcast(weights, {num_samples})
        # :type is optional, and the branches above already work without it
        if type, do: Nx.as_type(weights, type), else: weights

      true ->
        raise ArgumentError,
              "invalid value for :weights option: expected list or tensor of positive numbers of size #{num_samples}, got: #{inspect(weights)}"
    end
  end

  deftransform valid_broadcast!(n_dims, shape1, shape2) do
    if tuple_size(shape1) != tuple_size(shape2) do
      raise ArgumentError,
            "expected shapes to have same rank, got #{inspect(tuple_size(shape1))} and #{inspect(tuple_size(shape2))}"
    end

    valid_broadcast(n_dims, n_dims, shape1, shape2)
  end

  deftransformp valid_broadcast(0, _n_dims, _shape1, _shape2), do: true

  deftransformp valid_broadcast(to_parse, n_dims, shape1, shape2) do
    dim1 = elem(shape1, n_dims - to_parse)
    dim2 = elem(shape2, n_dims - to_parse)

    if not (dim1 == 1 or dim2 == 1 or dim2 == dim1) do
      raise ArgumentError,
            "tensors must be broadcast compatible, got tensors with shapes #{inspect(shape1)} and #{inspect(shape2)}"
    end

    valid_broadcast(to_parse - 1, n_dims, shape1, shape2)
  end
end
