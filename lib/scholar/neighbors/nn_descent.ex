defmodule Scholar.Neighbors.NNDescent do
  @moduledoc """
  Nearest Neighbors Descent (NND) is an algorithm that calculates Approximated Nearest Neighbors (ANN)
  for a given set of points[1].

  It is implemented using Random Projection Forest[2].

  ## References

    [1] [Efficient K-Nearest Neighbor Graph Construction for Generic Similarity Measures](https://www.cs.princeton.edu/cass/papers/www11.pdf).
    [2] [Randomized partition trees for nearest neighbor search](https://cseweb.ucsd.edu/~dasgupta/papers/exactnn-algo.pdf)
  """

  import Nx.Defn
  import Scholar.Shared
  alias Scholar.Metrics.Distance
  alias Scholar.Neighbors.RandomProjectionForest

  @derive {Nx.Container,
           containers: [:nearest_neighbors, :distances, :forest, :train_data],
           keep: [:is_forest_computed?, :metric]}
  defstruct [:nearest_neighbors, :distances, :forest, :train_data, :is_forest_computed?, :metric]

  opts = [
    num_neighbors: [
      type: :pos_integer,
      required: true,
      doc: "The number of neighbors to use in queries"
    ],
    max_candidates: [
      type: :pos_integer,
      default: 60,
      doc: "The maximum number of candidate neighbors to consider"
    ],
    key: [
      type: {:custom, Scholar.Options, :key, []},
      doc: """
      Determines random number generation for centroid initialization.
      If the key is not provided, it is set to `Nx.Random.key(System.system_time())`.
      """
    ],
    max_iterations: [
      type: :pos_integer,
      default: 300,
      doc: "Maximum number of iterations of the k-means algorithm for a single run."
    ],
    tol: [
      type: {:custom, Scholar.Options, :positive_number, []},
      default: 1.0e-4,
      doc: """
      Relative tolerance with regards to Frobenius norm of the difference in
      the cluster centers of two consecutive iterations to declare convergence.
      """
    ],
    tree_init?: [
      type: :boolean,
      default: true,
      doc: "Whether to use the tree initialization."
    ],
    metric: [
      type: {:in, [:squared_euclidean, :euclidean, :manhattan, :cosine, :chebyshev]},
      default: :squared_euclidean,
      doc: "The distance metric to use."
    ]
  ]

  query_opts = [
    pruning_probability: [
      type: :float,
      default: 1.0,
      doc: """
      The probability of pruning a dimension in the random projection tree.
      """
    ],
    prunning_factor: [
      type: :float,
      default: 1.5,
      doc: """
      The factor by which the number of points in a leaf should be smaller than
      the number of points in the root node.
      """
    ],
    eps: [
      type: :float,
      default: 1.0e-3,
      doc: """
      The minimum value that distinguish between two different points.
      """
    ],
    num_neighbors: [
      type: :pos_integer,
      required: true,
      doc: "The number of neighbors to use in queries"
    ],
    key: [
      type: {:custom, Scholar.Options, :key, []},
      doc: """
      Determines random number generation for centroid initialization.
      If the key is not provided, it is set to `Nx.Random.key(System.system_time())`.
      """
    ],
    metric: [
      type: {:in, [:squared_euclidean, :euclidean, :manhattan, :cosine, :chebyshev]},
      default: :squared_euclidean,
      doc: "The distance metric to use."
    ]
  ]

  @opts_schema NimbleOptions.new!(opts)
  @query_opts_schema NimbleOptions.new!(query_opts)

  @doc """
  Calculates the approximate nearest neighbors for a given set of points. It
  returns a struct containing two tensors:

  * `nearest_neighbors` - the indices of the nearest neighbors
  * `distances` - the distances to the nearest neighbors

  ## Examples

      iex> data = Nx.iota({10, 5})
      iex> key = Nx.Random.key(12)
      iex> Scholar.Neighbors.NNDescent.fit(data, num_neighbors: 3, key: key)
  """
  deftransform fit(tensor, opts \\ []) do
    opts =
      if Keyword.has_key?(opts, :max_candidates) do
        opts
      else
        Keyword.put(opts, :max_candidates, min(60, opts[:num_neighbors]))
      end

    opts = NimbleOptions.validate!(opts, @opts_schema)

    if opts[:tree_init?] and opts[:metric] not in [:euclidean, :squared_euclidean] do
      raise ArgumentError, "the tree initialization is available only for Euclidean metric"
    end

    opts =
      Keyword.put(opts, :num_trees, 5 + Kernel.round(:math.pow(Nx.axis_size(tensor, 0), 0.25)))

    num_samples = Nx.axis_size(tensor, 0)

    key = Keyword.get_lazy(opts, :key, fn -> Nx.Random.key(System.system_time()) end)

    opts =
      Keyword.put(
        opts,
        :max_candidates,
        min(num_samples, min(opts[:max_candidates], opts[:num_neighbors]))
      )

    nn_descent(tensor, key, opts)
  end

  deftransformp handle_dist(x, y, opts \\ []) do
    apply(Distance, opts[:metric], [x, y, [axes: opts[:axes]]])
  end

  # Initializes the graph. It returns a tuple of three tensors:

  # * `indices` - the indices of the neighbors
  # * `keys` - the distances to the neighbors
  # * `flags` - flags indicating whether the neighbor is a new candidate or an old candidate
  defnp initialize_graph(tensor, opts) do
    num_neighbors = opts[:num_neighbors]
    num_samples = Nx.axis_size(tensor, 0)

    {Nx.broadcast(Nx.s64(-1), {num_samples, num_neighbors}),
     Nx.broadcast(Nx.Constants.infinity(to_float_type(tensor)), {num_samples, num_neighbors}),
     Nx.broadcast(Nx.s8(1), {num_samples, num_neighbors})}
  end

  # Upper bound on the number of elements gathered at once to compute distances.
  @block_elements 2 ** 24

  # This function applies the NN-descent algorithm to construct an approximate
  # nearest neighbor graph. Every iteration samples new and old candidates for
  # each point among its forward and reverse neighbors, and then each point pulls
  # the candidates of its candidates into its own list of neighbors. All points
  # are updated at once, in blocks of rows.
  defnp nn_descent(data, key, opts \\ []) do
    num_samples = Nx.axis_size(data, 0)
    num_neighbors = opts[:num_neighbors]

    {forest, init_proposals} =
      if opts[:tree_init?] do
        forest =
          RandomProjectionForest.fit(data,
            key: key,
            num_trees: opts[:num_trees],
            min_leaf_size: min(div(Nx.axis_size(data, 0), 2), max(opts[:num_neighbors], 10)),
            num_neighbors: opts[:num_neighbors]
          )

        leaves = RandomProjectionForest.get_leaves(forest, data) |> Nx.as_type(:s64)
        {forest, leaves}
      else
        {Nx.tensor(:nan), Nx.broadcast(Nx.s64(-1), {num_samples, 1})}
      end

    {random, key} =
      Nx.Random.randint(key, 0, num_samples, shape: {num_samples, num_neighbors}, type: :s64)

    init_proposals = Nx.concatenate([init_proposals, random], axis: 1)
    {curr_graph, _} = update_graph(data, initialize_graph(data, opts), init_proposals, opts)

    max_iters = opts[:max_iterations]
    tol = opts[:tol]

    {{curr_graph, _i}, _} =
      while {{curr_graph, i = Nx.u64(0)}, {stop = Nx.u8(0), key, data}},
            i < max_iters and not stop do
        {indices, keys, flags} = curr_graph
        {new_candidates, old_candidates, key} = sample_candidates(curr_graph, key, opts)

        # neighbors sampled as new candidates are not new anymore
        sampled =
          Nx.any(Nx.new_axis(indices, 2) == Nx.new_axis(new_candidates, 1), axes: [2])

        curr_graph = {indices, keys, Nx.as_type(flags and not sampled, Nx.type(flags))}

        {curr_graph, num_updates} =
          local_join(data, curr_graph, new_candidates, old_candidates, opts)

        stop = num_updates < tol * num_samples * min(num_neighbors, num_samples)
        {{curr_graph, i + 1}, {stop, key, data}}
      end

    {indices, keys, _flags} = curr_graph
    self = Nx.iota({num_samples, 1}, type: :s64)
    zero = Nx.broadcast(Nx.tensor(0, type: Nx.type(keys)), {num_samples, 1})

    %__MODULE__{
      nearest_neighbors: Nx.concatenate([self, indices], axis: 1)[[.., 0..(num_neighbors - 1)]],
      distances: Nx.concatenate([zero, keys], axis: 1)[[.., 0..(num_neighbors - 1)]],
      forest: forest,
      train_data: data,
      is_forest_computed?: opts[:tree_init?],
      metric: opts[:metric]
    }
  end

  # Merges the proposed neighbors (-1 for none) of every point into the graph.
  defnp update_graph(data, curr_graph, proposals, opts) do
    {num_samples, num_proposals} = Nx.shape(proposals)
    block_size = block_size(data, num_proposals)

    {{curr_graph, num_updates}, _} =
      while {{curr_graph, num_updates = Nx.s64(0)}, {data, proposals, i = Nx.s64(0)}},
            i < ceil_div(num_samples, block_size) do
        start = Nx.min(i * block_size, num_samples - block_size)
        block = Nx.slice_along_axis(proposals, start, block_size, axis: 0)
        {curr_graph, block_updates} = update_rows(data, curr_graph, start, block, opts)
        {{curr_graph, num_updates + block_updates}, {data, proposals, i + 1}}
      end

    {curr_graph, num_updates}
  end

  # For every point a, proposes every b that is a candidate of a candidate u of a,
  # as long as u is a new candidate of a or b is a new candidate of u.
  defnp local_join(data, curr_graph, new_candidates, old_candidates, opts) do
    {num_samples, max_candidates} = Nx.shape(new_candidates)
    candidates = Nx.concatenate([new_candidates, old_candidates], axis: 1)

    new? =
      Nx.concatenate(
        [
          Nx.broadcast(Nx.u8(1), {num_samples, max_candidates}),
          Nx.broadcast(Nx.u8(0), {num_samples, max_candidates})
        ],
        axis: 1
      )

    num_proposals = 4 * max_candidates * max_candidates
    block_size = block_size(data, num_proposals)

    {{curr_graph, num_updates}, _} =
      while {{curr_graph, num_updates = Nx.s64(0)}, {data, candidates, new?, i = Nx.s64(0)}},
            i < ceil_div(num_samples, block_size) do
        start = Nx.min(i * block_size, num_samples - block_size)
        block = Nx.slice_along_axis(candidates, start, block_size, axis: 0)
        block_new? = Nx.slice_along_axis(new?, start, block_size, axis: 0)
        second = Nx.take(candidates, Nx.max(block, 0))
        second_new? = Nx.take(new?, Nx.max(block, 0))

        use? =
          Nx.new_axis(block != -1, 2) and second != -1 and
            (Nx.new_axis(block_new?, 2) or second_new?)

        proposals = Nx.select(use?, second, -1) |> Nx.reshape({block_size, num_proposals})
        {curr_graph, block_updates} = update_rows(data, curr_graph, start, proposals, opts)
        {{curr_graph, num_updates + block_updates}, {data, candidates, new?, i + 1}}
      end

    {curr_graph, num_updates}
  end

  # Merges proposals into the rows of the graph from start on. Each row drops itself and
  # duplicates and keeps its closest neighbors. Returns how many proposals were added.
  defnp update_rows(data, curr_graph, start, proposals, opts) do
    {indices, keys, flags} = curr_graph
    {block_size, num_proposals} = Nx.shape(proposals)
    num_neighbors = Nx.axis_size(indices, 1)
    rows = Nx.iota({block_size, 1}, type: :s64) + start

    proposal_keys =
      handle_dist(
        Nx.broadcast(Nx.take(data, rows), {block_size, num_proposals, Nx.axis_size(data, 1)}),
        Nx.take(data, Nx.max(proposals, 0)),
        metric: opts[:metric],
        axes: [-1]
      )
      |> Nx.as_type(Nx.type(keys))

    proposals = Nx.select(proposals == rows, -1, proposals)

    proposal_keys =
      Nx.select(proposals == -1, Nx.Constants.infinity(Nx.type(keys)), proposal_keys)

    block_indices = Nx.slice_along_axis(indices, start, block_size, axis: 0)
    block_keys = Nx.slice_along_axis(keys, start, block_size, axis: 0)
    block_flags = Nx.slice_along_axis(flags, start, block_size, axis: 0)

    all_indices = Nx.concatenate([block_indices, proposals], axis: 1)
    all_keys = Nx.concatenate([block_keys, proposal_keys], axis: 1)

    width = num_neighbors + num_proposals

    # Sorting indices packed with their positions is much faster than an argsort,
    # and keeps the current neighbors before the proposals of the same index.
    packed = Nx.sort((all_indices + 1) * width + Nx.iota({block_size, width}, axis: 1), axis: 1)
    all_indices = Nx.quotient(packed, width) - 1
    positions = Nx.remainder(packed, width)

    duplicate? =
      Nx.concatenate(
        [
          Nx.broadcast(Nx.u8(0), {block_size, 1}),
          all_indices[[.., 1..-1//1]] == all_indices[[.., 0..-2//1]]
        ],
        axis: 1
      )

    all_keys =
      Nx.select(
        duplicate? or all_indices == -1,
        Nx.Constants.infinity(Nx.type(keys)),
        Nx.take_along_axis(all_keys, positions, axis: 1)
      )

    {_, top} = Nx.top_k(-all_keys, k: num_neighbors)
    block_keys = Nx.take_along_axis(all_keys, top, axis: 1)
    found? = Nx.is_infinity(block_keys) == 0
    block_indices = Nx.select(found?, Nx.take_along_axis(all_indices, top, axis: 1), -1)
    top_positions = Nx.take_along_axis(positions, top, axis: 1)
    proposed? = top_positions >= num_neighbors

    block_flags =
      Nx.select(
        proposed?,
        Nx.s8(1),
        Nx.take_along_axis(block_flags, Nx.min(top_positions, num_neighbors - 1), axis: 1)
      )

    num_updates = Nx.sum(proposed? and found?)

    {{Nx.put_slice(indices, [start, 0], block_indices),
      Nx.put_slice(keys, [start, 0], block_keys), Nx.put_slice(flags, [start, 0], block_flags)},
     num_updates}
  end

  # Samples, for every point, at most max_candidates of its forward and reverse
  # neighbors among the new ones and among the old ones.
  defnp sample_candidates(curr_graph, key, opts) do
    {indices, _keys, flags} = curr_graph
    max_candidates = opts[:max_candidates]
    valid? = indices != -1
    {new_candidates, key} = sample_edges(indices, valid? and flags, key, max_candidates)
    {old_candidates, key} = sample_edges(indices, valid? and not flags, key, max_candidates)
    {new_candidates, old_candidates, key}
  end

  # Takes the masked edges in both directions and keeps, for every point, at most
  # max_candidates distinct endpoints chosen at random (-1 for none). Sorting packed
  # integers is used instead of argsort, which is much slower.
  defnp sample_edges(indices, mask, key, max_candidates) do
    {num_samples, num_neighbors} = Nx.shape(indices)
    num_edges = 2 * num_samples * num_neighbors
    rows = Nx.broadcast(Nx.iota({num_samples, 1}, type: :s64), {num_samples, num_neighbors})
    owners = Nx.concatenate([Nx.flatten(rows), Nx.flatten(indices)])
    members = Nx.concatenate([Nx.flatten(indices), Nx.flatten(rows)])
    mask = Nx.concatenate([Nx.flatten(mask), Nx.flatten(mask)])
    # Edges left out go to an extra owner past the last point.
    owners = Nx.select(mask, owners, num_samples)

    packed = Nx.sort(owners * (num_samples + 1) + members + 1)
    owners = Nx.quotient(packed, num_samples + 1)
    members = Nx.remainder(packed, num_samples + 1) - 1
    duplicate? = Nx.concatenate([Nx.tensor([0], type: :u8), packed[1..-1//1] == packed[0..-2//1]])
    owners = Nx.select(duplicate?, num_samples, owners)

    priority_size = priority_size(num_samples, num_edges)
    {priorities, key} = Nx.Random.randint(key, 0, priority_size, shape: {num_edges}, type: :s64)
    positions = Nx.iota({num_edges}, type: :s64)
    packed = Nx.sort((owners * priority_size + priorities) * num_edges + positions)
    owners = Nx.quotient(packed, Nx.s64(num_edges * priority_size))
    members = Nx.take(members, Nx.remainder(packed, num_edges))

    first? = Nx.concatenate([Nx.tensor([1], type: :u8), owners[1..-1//1] != owners[0..-2//1]])
    ranks = positions - Nx.cumulative_max(Nx.select(first?, positions, 0))
    keep? = owners < num_samples and ranks < max_candidates

    targets =
      Nx.stack([Nx.select(keep?, owners, num_samples), Nx.select(keep?, ranks, 0)], axis: 1)

    candidates =
      Nx.broadcast(Nx.s64(-1), {num_samples + 1, max_candidates})
      |> Nx.indexed_put(targets, Nx.select(keep?, members, -1))
      |> Nx.slice_along_axis(0, num_samples, axis: 0)

    {candidates, key}
  end

  # Largest power of two that packs owners, priorities and positions into 62 bits.
  deftransformp priority_size(num_samples, num_edges) do
    bits = 62 - bit_length(num_samples + 1) - bit_length(num_edges)
    2 ** (bits |> min(20) |> max(0))
  end

  defp bit_length(n), do: length(Integer.digits(n, 2))

  deftransformp block_size(data, num_proposals) do
    {num_samples, num_features} = Nx.shape(data)
    block_size = div(@block_elements, num_proposals * num_features)
    block_size |> max(1) |> min(num_samples)
  end

  deftransformp ceil_div(a, b), do: div(a + b - 1, b)

  # Procedure that adds neighbor to the graph according to the provided distance (key)
  # and flag.
  defnp add_neighbor(curr_graph, index0, index1, key, flag) do
    {indices, keys, flags} = curr_graph
    num_nodes = Nx.axis_size(indices, 1)

    stop =
      if key >= keys[[index0, 0]] do
        Nx.u8(1)
      else
        Nx.u8(0)
      end

    stop = stop or Nx.any(indices[index0] == index1)

    if stop do
      curr_graph
    else
      {{indices, keys, flags, curr, _}, _} =
        while {{indices, keys, flags, curr = Nx.s64(0), swap = Nx.s64(0)},
               {index0, stop, key, flag}},
              not stop do
          left_child = 2 * curr + 1
          right_child = left_child + 1

          {swap, stop} =
            cond do
              left_child >= num_nodes ->
                {swap, Nx.u8(1)}

              right_child >= num_nodes and keys[[index0, left_child]] > key ->
                {left_child, stop}

              right_child >= num_nodes and keys[[index0, left_child]] <= key ->
                {swap, Nx.u8(1)}

              keys[[index0, left_child]] >= keys[[index0, right_child]] and
                  keys[[index0, left_child]] > key ->
                {left_child, stop}

              keys[[index0, left_child]] >= keys[[index0, right_child]] and
                  keys[[index0, left_child]] <= key ->
                {swap, Nx.u8(1)}

              keys[[index0, right_child]] > key ->
                {right_child, stop}

              keys[[index0, right_child]] <= key ->
                {swap, Nx.u8(1)}

              true ->
                {swap, Nx.u8(1)}
            end

          index0_ext = Nx.new_axis(index0, 0)
          curr_ext = Nx.new_axis(curr, 0)

          indices =
            Nx.indexed_put(
              indices,
              Nx.concatenate([index0_ext, curr_ext]),
              indices[[index0, swap]]
            )

          keys =
            Nx.indexed_put(keys, Nx.concatenate([index0_ext, curr_ext]), keys[[index0, swap]])

          flags =
            if flag != Nx.s8(-1),
              do:
                Nx.indexed_put(
                  flags,
                  Nx.concatenate([index0_ext, curr_ext]),
                  flags[[index0, swap]]
                ),
              else: flags

          curr = swap
          {{indices, keys, flags, curr, swap}, {index0, stop, key, flag}}
        end

      index0_ext = Nx.new_axis(index0, 0)
      curr_ext = Nx.new_axis(curr, 0)
      indices = Nx.indexed_put(indices, Nx.concatenate([index0_ext, curr_ext]), index1)
      keys = Nx.indexed_put(keys, Nx.concatenate([index0_ext, curr_ext]), key)

      flags =
        if flag != Nx.s8(-1),
          do: Nx.indexed_put(flags, Nx.concatenate([index0_ext, curr_ext]), flag),
          else: flags

      {indices, keys, flags}
    end
  end

  defnp prune_long_edges(data, indices, keys, rng_key, opts) do
    pruning_probability = opts[:pruning_probability]
    {num_heaps, num_nodes} = Nx.shape(indices)

    new_indices_init = Nx.broadcast(Nx.s64(-1), {num_nodes})
    new_keys_init = Nx.broadcast(Nx.Constants.max_finite(to_float_type(data)), {num_nodes})

    {{indices, keys}, _} =
      while {{indices, keys}, {i = Nx.s64(0), data, new_indices_init, new_keys_init, rng_key}},
            i < num_heaps do
        new_indices_size = Nx.s64(0)
        new_indices = new_indices_init
        new_keys = new_keys_init

        # First element -> node itself so we prune it.
        {{new_indices, new_keys, _new_indices_size}, _} =
          while {{new_indices, new_keys, new_indices_size},
                 {j = Nx.s64(1), i, data, indices, keys, rng_key}},
                j < num_nodes do
            index = indices[[i, j]]
            key = keys[[i, j]]

            if index == Nx.s64(-1) do
              {{new_indices, new_keys, new_indices_size},
               {j + 1, i, data, indices, keys, rng_key}}
            else
              add_node? = Nx.u8(1)
              stop = Nx.u8(0)

              {add_node?, _} =
                while {add_node?,
                       {k = Nx.s64(0), i, index, key, data, stop, new_indices, new_keys,
                        new_indices_size, rng_key}},
                      k < new_indices_size and not stop do
                  new_index = new_indices[[k]]
                  new_key = new_keys[[k]]

                  d = handle_dist(data[index], data[new_index], metric: opts[:metric])

                  {add_node?, stop, rng_key} =
                    if new_key > opts[:eps] and d < key do
                      {temp, rng_key} = Nx.Random.uniform(rng_key, type: :f32)

                      if temp < pruning_probability do
                        {Nx.u8(0), Nx.u8(1), rng_key}
                      else
                        {add_node?, stop, rng_key}
                      end
                    else
                      {add_node?, stop, rng_key}
                    end

                  {add_node?,
                   {k + 1, i, index, key, data, stop, new_indices, new_keys, new_indices_size,
                    rng_key}}
                end

              {new_indices, new_keys, new_indices_size} =
                if add_node? do
                  new_indices =
                    Nx.indexed_put(new_indices, Nx.new_axis(new_indices_size, 0), index)

                  new_keys = Nx.indexed_put(new_keys, Nx.new_axis(new_indices_size, 0), key)
                  {new_indices, new_keys, new_indices_size + 1}
                else
                  {new_indices, new_keys, new_indices_size}
                end

              {{new_indices, new_keys, new_indices_size},
               {j + 1, i, data, indices, keys, rng_key}}
            end
          end

        indices = Nx.put_slice(indices, [i, 0], Nx.new_axis(new_indices, 0))
        keys = Nx.put_slice(keys, [i, 0], Nx.new_axis(new_keys, 0))

        {{indices, keys}, {i + 1, data, new_indices_init, new_keys_init, rng_key}}
      end

    {indices, keys}
  end

  # prepare all needed data for query

  defnp prepare(data, indices, keys, key, opts) do
    {num_heaps, num_nodes} = Nx.shape(indices)

    {indices, keys} = prune_long_edges(data, indices, keys, key, opts)

    search_graph = initialize_graph(data, opts)

    {search_graph, _} =
      while {search_graph, {indices, keys, i = 0}}, i < num_heaps do
        {{search_graph, indices, keys, i}, _} =
          while {{search_graph, indices, keys, i}, j = 0}, j < num_nodes do
            index = indices[[i, j]]

            search_graph =
              if index != Nx.s64(-1) do
                d = keys[[i, j]]
                search_graph = add_neighbor(search_graph, i, index, d, Nx.s8(-1))
                add_neighbor(search_graph, index, i, d, Nx.s8(-1))
              else
                search_graph
              end

            {{search_graph, indices, keys, i}, j + 1}
          end

        {search_graph, {indices, keys, i + 1}}
      end

    {search_indices, search_distances, search_flags} = search_graph
    ord = Nx.argsort(search_distances, axis: 1, stable: true)

    search_indices = Nx.take_along_axis(search_indices, ord, axis: 1)
    search_distances = Nx.take_along_axis(search_distances, ord, axis: 1)

    {search_indices, search_distances, search_flags}
  end

  @doc """
  Query the training data for the nearest neighbors of the query data.

  Use this function if you query for the first time on a training data.
  It will compute search graph that can be reused in the future queries.

  ## Examples

      iex> data = Nx.iota({10, 5})
      iex> query_data = Nx.tensor([[1,7,32,6,2], [1,4,5,2,5], [1,3,67,12,4]])
      iex> key = Nx.Random.key(12)
      iex> nn = Scholar.Neighbors.NNDescent.fit(data, num_neighbors: 3)
      iex> Scholar.Neighbors.NNDescent.query(nn, query_data, num_neighbors: 5, key: key)
  """
  deftransform query(
                 %__MODULE__{
                   nearest_neighbors: nearest_neighbors,
                   distances: distances,
                   forest: forest,
                   is_forest_computed?: is_forest_computed?,
                   train_data: train_data
                 } = nn,
                 query_data,
                 opts
               ) do
    opts = NimbleOptions.validate!(opts, @query_opts_schema)
    key = Keyword.get_lazy(opts, :key, fn -> Nx.Random.key(System.system_time()) end)
    search_graph = prepare(train_data, nearest_neighbors, distances, key, opts)

    forest =
      if is_forest_computed? do
        forest
      else
        RandomProjectionForest.fit(train_data,
          num_trees: 1,
          num_neighbors: Nx.axis_size(nearest_neighbors, 1),
          key: key
        )
      end

    query_n(
      nn,
      query_data,
      train_data,
      search_graph,
      forest,
      key,
      opts
    )
  end

  @doc """
  Query the training data for the nearest neighbors of the query data.

  Use this function if you have already queried training data.
  It will compute search graph that can be reused in the future queries.

  ## Examples

      iex> data = Nx.iota({10, 5})
      iex> query_data = Nx.tensor([[1,7,32,6,2], [1,4,5,2,5], [1,3,67,12,4]])
      iex> key = Nx.Random.key(12)
      iex> nn = Scholar.Neighbors.NNDescent.fit(data, num_neighbors: 3)
      iex> {_indices, _distances, search_graph} = Scholar.Neighbors.NNDescent.query(nn, query_data, num_neighbors: 5, key: key)
      iex> query_data2 = Nx.tensor([[2,7,32,6,2], [1,4,6,2,5], [1,3,67,12,3]])
      iex> Scholar.Neighbors.NNDescent.query(nn, query_data2, search_graph, num_neighbors: 5, key: key)
  """
  deftransform query(
                 %__MODULE__{
                   forest: forest,
                   is_forest_computed?: is_forest_computed?,
                   train_data: train_data,
                   nearest_neighbors: nearest_neighbors
                 } = nn,
                 query_data,
                 search_graph,
                 opts
               ) do
    opts = NimbleOptions.validate!(opts, @query_opts_schema)
    key = Keyword.get_lazy(opts, :key, fn -> Nx.Random.key(System.system_time()) end)

    forest =
      if is_forest_computed? do
        forest
      else
        RandomProjectionForest.fit(train_data,
          num_trees: 1,
          num_neighbors: Nx.axis_size(nearest_neighbors, 1),
          key: key
        )
      end

    query_n(
      nn,
      query_data,
      train_data,
      search_graph,
      forest,
      key,
      opts
    )
  end

  defn query_n(
         %__MODULE__{nearest_neighbors: nearest_neighbors, metric: metric},
         query_data,
         train_data,
         search_graph,
         forest,
         rng_key,
         opts
       ) do
    train_data_size = Nx.axis_size(train_data, 0)
    {query_indices, query_keys, query_flags} = initialize_graph(query_data, opts)

    {num_heaps, num_nodes} = Nx.shape(query_indices)

    # {initial_candidates, _} = RandomProjectionForest.predict(forest, query_data)
    initial_candidates = RandomProjectionForest.get_leaves(forest, query_data)

    {{query_indices, query_keys, _query_flags}, _query_data, search_graph, _initial_candidates,
     _train_data, _rng_key, _i} =
      while {{query_indices, query_keys, query_flags}, query_data, search_graph,
             initial_candidates, train_data, rng_key, i = 0},
            i < num_heaps do
        visited = Nx.broadcast(Nx.u8(0), {train_data_size})

        heap_dists =
          Nx.broadcast(
            Nx.tensor(0.0, type: to_float_type(query_data)),
            {Nx.axis_size(nearest_neighbors, 1) * 2}
          )

        heap_indices = Nx.broadcast(Nx.s64(0), {Nx.axis_size(nearest_neighbors, 1) * 2})
        heap = {heap_indices, heap_dists}

        {{query_indices, query_keys, query_flags}, {visited, heap},
         {query_data, search_graph, initial_candidates, train_data, i, _stop, j}} =
          while {{query_indices, query_keys, query_flags}, {visited, heap},
                 {query_data, search_graph, initial_candidates, train_data, i, stop = Nx.u8(0),
                  j = 0}},
                j < Nx.axis_size(nearest_neighbors, 1) and not stop do
            if initial_candidates[i][j] != Nx.s64(-1) do
              d = handle_dist(train_data[initial_candidates[i][j]], query_data[i], metric: metric)

              visited =
                Nx.indexed_put(visited, Nx.new_axis(initial_candidates[i][j], 0), Nx.u8(1))

              {query_indices, query_keys, query_flags} =
                add_neighbor(
                  {query_indices, query_keys, query_flags},
                  i,
                  initial_candidates[i][j],
                  d,
                  Nx.s8(-1)
                )

              heap = min_heap_insert(heap, d, initial_candidates[i][j])

              {{query_indices, query_keys, query_flags}, {visited, heap},
               {query_data, search_graph, initial_candidates, train_data, i, Nx.u8(0), j + 1}}
            else
              {{query_indices, query_keys, query_flags}, {visited, heap},
               {query_data, search_graph, initial_candidates, train_data, i, Nx.u8(1), j}}
            end
          end

        {{query_indices, query_keys, query_flags}, {visited, heap}, _} =
          while {{query_indices, query_keys, query_flags}, {visited, heap},
                 {query_data, search_graph, initial_candidates, train_data, rng_key, i,
                  stop = Nx.u8(0), k = j}},
                k < Nx.axis_size(nearest_neighbors, 1) and not stop do
            {index, rng_key} = Nx.Random.randint(rng_key, 0, Nx.axis_size(train_data, 0))

            if not visited[index] do
              d = handle_dist(train_data[index], query_data[i], metric: metric)
              visited = Nx.indexed_put(visited, Nx.new_axis(index, 0), Nx.u8(1))

              {query_indices, query_keys, query_flags} =
                add_neighbor(
                  {query_indices, query_keys, query_flags},
                  i,
                  index,
                  d,
                  Nx.s8(-1)
                )

              heap = min_heap_insert(heap, d, index)

              {{query_indices, query_keys, query_flags}, {visited, heap},
               {query_data, search_graph, initial_candidates, train_data, rng_key, i, Nx.u8(0),
                k + 1}}
            else
              {{query_indices, query_keys, query_flags}, {visited, heap},
               {query_data, search_graph, initial_candidates, train_data, rng_key, i, Nx.u8(1), k}}
            end
          end

        {heap, {min_dist, min_index}} = min_heap_pop(heap)

        dist_bound =
          (Nx.tensor(1.0, type: to_float_type(query_data)) + opts[:eps]) * query_keys[[i, 0]]

        {search_indices, search_keys, search_flags} = search_graph

        # # SEARCH
        {{query_indices, query_keys, query_flags}, {_visited, _heap, _min_dist, _min_index},
         query_data, search_graph, initial_candidates, train_data, i, _dist_bound, _stop} =
          while {{query_indices, query_keys, query_flags}, {visited, heap, min_dist, min_index},
                 query_data, {search_indices, search_keys, search_flags}, initial_candidates,
                 train_data, i, dist_bound, stop},
                min_dist < dist_bound and
                  not stop do
            {{query_indices, query_keys, query_flags}, {visited, heap, _min_dist, _min_index},
             query_data, _, initial_candidates, train_data, i, dist_bound, _stop_inner, _} =
              while {{query_indices, query_keys, query_flags},
                     {visited, heap, min_dist, min_index}, query_data,
                     {search_indices, search_keys, search_flags}, initial_candidates, train_data,
                     i, dist_bound, stop_inner = Nx.u8(0), k = 0},
                    k < num_nodes and not stop_inner do
                j = search_indices[[min_index, k]]

                if j == Nx.s64(-1) do
                  {{query_indices, query_keys, query_flags}, {visited, heap, min_dist, min_index},
                   query_data, {search_indices, search_keys, search_flags}, initial_candidates,
                   train_data, i, dist_bound, Nx.u8(1), k}
                else
                  if visited[j] do
                    {{query_indices, query_keys, query_flags},
                     {visited, heap, min_dist, min_index}, query_data,
                     {search_indices, search_keys, search_flags}, initial_candidates, train_data,
                     i, dist_bound, stop_inner, k + 1}
                  else
                    d = handle_dist(train_data[j], query_data[i], metric: metric)
                    visited = Nx.indexed_put(visited, Nx.new_axis(j, 0), Nx.u8(1))

                    if d < dist_bound do
                      {query_indices, query_keys, query_flags} =
                        add_neighbor(
                          {query_indices, query_keys, query_flags},
                          i,
                          j,
                          d,
                          Nx.s8(-1)
                        )

                      heap = min_heap_insert(heap, d, j)

                      dist_bound =
                        (Nx.tensor(1.0, type: to_float_type(query_data)) + opts[:eps]) *
                          query_keys[[i, 0]]

                      {{query_indices, query_keys, query_flags},
                       {visited, heap, min_dist, min_index}, query_data,
                       {search_indices, search_keys, search_flags}, initial_candidates,
                       train_data, i, dist_bound, stop_inner, k + 1}
                    else
                      {{query_indices, query_keys, query_flags},
                       {visited, heap, min_dist, min_index}, query_data,
                       {search_indices, search_keys, search_flags}, initial_candidates,
                       train_data, i, dist_bound, stop_inner, k + 1}
                    end
                  end
                end
              end

            {heap, {min_dist, min_index}, stop} =
              if heap_size(heap) == Nx.s64(0) do
                {heap, {-1.0, -1}, Nx.u8(1)}
              else
                {heap, {min_dist, min_index}} = min_heap_pop(heap)
                {heap, {min_dist, min_index}, Nx.u8(0)}
              end

            {{query_indices, query_keys, query_flags}, {visited, heap, min_dist, min_index},
             query_data, {search_indices, search_keys, search_flags}, initial_candidates,
             train_data, i, dist_bound, stop}
          end

        {{query_indices, query_keys, query_flags}, query_data, search_graph, initial_candidates,
         train_data, rng_key, i + 1}
      end

    ord = Nx.argsort(query_keys, axis: 1, stable: true)
    query_indices = Nx.take_along_axis(query_indices, ord, axis: 1)
    query_keys = Nx.take_along_axis(query_keys, ord, axis: 1)
    {query_indices, query_keys, search_graph}
  end

  defnp parent(index) do
    div(index, 2)
  end

  defnp left_child(index) do
    2 * index
  end

  defnp right_child(index) do
    2 * index + 1
  end

  defn heap_size({_heap_indices, heap_dists}) do
    Nx.as_type(heap_dists[0], :s64)
  end

  defnp _heap_size(heap_dists) do
    Nx.as_type(heap_dists[0], :s64)
  end

  defnp heapify_min({heap_indices, heap_dists}, index) do
    {{heap_indices, heap_dists}, _, _} =
      while {{heap_indices, heap_dists}, index, stop = Nx.u8(0)}, not stop do
        min_index = index
        left = left_child(index)
        right = right_child(index)

        min_index =
          if left <= _heap_size(heap_dists) and heap_dists[left] < heap_dists[min_index] do
            left
          else
            min_index
          end

        min_index =
          if right <= _heap_size(heap_dists) and heap_dists[right] < heap_dists[min_index] do
            right
          else
            min_index
          end

        {{heap_indices, heap_dists}, stop} =
          if min_index != index do
            temp_dist = heap_dists[index]
            heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(index, 0), heap_dists[min_index])
            heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(min_index, 0), temp_dist)

            temp_index = heap_indices[index]

            heap_indices =
              Nx.indexed_put(heap_indices, Nx.new_axis(index, 0), heap_indices[min_index])

            heap_indices = Nx.indexed_put(heap_indices, Nx.new_axis(min_index, 0), temp_index)
            {{heap_indices, heap_dists}, Nx.u8(0)}
          else
            {{heap_indices, heap_dists}, Nx.u8(1)}
          end

        {{heap_indices, heap_dists}, min_index, stop}
      end

    {Nx.as_type(heap_indices, :s64), heap_dists}
  end

  defn min_heap_insert({heap_indices, heap_dists}, val, id) do
    heap_dists = Nx.indexed_add(heap_dists, Nx.new_axis(0, 0), 1)
    heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(_heap_size(heap_dists), 0), val)
    heap_indices = Nx.indexed_put(heap_indices, Nx.new_axis(_heap_size(heap_dists), 0), id)
    index = _heap_size(heap_dists)

    {{heap_indices, heap_dists}, _} =
      while {{heap_indices, heap_dists}, index},
            index > 1 and heap_dists[index] < heap_dists[parent(index)] do
        temp_dist = heap_dists[parent(index)]
        heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(parent(index), 0), heap_dists[index])
        heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(index, 0), temp_dist)

        temp_index = heap_indices[parent(index)]

        heap_indices =
          Nx.indexed_put(heap_indices, Nx.new_axis(parent(index), 0), heap_indices[index])

        heap_indices = Nx.indexed_put(heap_indices, Nx.new_axis(index, 0), temp_index)

        index = parent(index)
        {{heap_indices, heap_dists}, index}
      end

    {Nx.as_type(heap_indices, :s64), heap_dists}
  end

  defn min_heap_pop({heap_indices, heap_dists}) do
    min_dist = heap_dists[1]
    mid_id = heap_indices[1]

    heap_dists = Nx.indexed_put(heap_dists, Nx.new_axis(1, 0), heap_dists[_heap_size(heap_dists)])

    heap_indices =
      Nx.indexed_put(heap_indices, Nx.new_axis(1, 0), heap_indices[_heap_size(heap_dists)])

    heap_dists = Nx.indexed_add(heap_dists, Nx.new_axis(0, 0), -1)

    {heap_indices, heap_dists} = heapify_min({heap_indices, heap_dists}, 1)
    {{Nx.as_type(heap_indices, :s64), heap_dists}, {min_dist, mid_id}}
  end
end
