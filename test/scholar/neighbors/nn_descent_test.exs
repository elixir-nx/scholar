defmodule Scholar.Neighbors.NNDescentTest do
  use Scholar.Case, async: true
  alias Scholar.Neighbors.NNDescent
  doctest NNDescent

  test "every point is its own neighbor when num_neighbors is 1" do
    key = Nx.Random.key(12)
    {tensor, key} = Nx.Random.uniform(key, shape: {10, 5})
    size = Nx.axis_size(tensor, 0)

    %NNDescent{nearest_neighbors: nearest_neighbors, distances: distances} =
      NNDescent.fit(tensor,
        num_neighbors: 1,
        key: key
      )

    assert Nx.flatten(nearest_neighbors) == Nx.iota({size}, type: :s64)
    assert Nx.flatten(distances) == Nx.broadcast(0.0, {size})
  end

  describe "fit" do
    setup do
      key = Nx.Random.key(42)
      {centers, key} = Nx.Random.normal(key, 0.0, 5.0, shape: {5, 4})
      {labels, key} = Nx.Random.randint(key, 0, 5, shape: {50})
      {noise, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {50, 4})
      %{data: Nx.add(Nx.take(centers, labels), noise), key: key}
    end

    for metric <- [:squared_euclidean, :euclidean, :manhattan, :cosine, :chebyshev] do
      test "finds the exact neighbors with #{metric}", %{data: data, key: key} do
        model =
          NNDescent.fit(data,
            num_neighbors: 10,
            metric: unquote(metric),
            tree_init?: false,
            key: key
          )

        {indices, distances} = exact_neighbors(data, 10, unquote(metric))
        assert_all_close(model.nearest_neighbors, indices)
        assert_all_close(model.distances, distances)
      end
    end

    test "finds the exact neighbors with tree initialization", %{data: data, key: key} do
      model = NNDescent.fit(data, num_neighbors: 10, tree_init?: true, key: key)
      {indices, distances} = exact_neighbors(data, 10, :squared_euclidean)
      assert_all_close(model.nearest_neighbors, indices)
      assert_all_close(model.distances, distances)
    end

    test "works with jit_apply", %{data: data, key: key} do
      model = Nx.Defn.jit_apply(&NNDescent.fit(&1, num_neighbors: 10, key: &2), [data, key])
      {indices, distances} = exact_neighbors(data, 10, :squared_euclidean)
      assert_all_close(model.nearest_neighbors, indices)
      assert_all_close(model.distances, distances)
    end

    test "pads with -1 when there are fewer points than neighbors" do
      data = Nx.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
      model = NNDescent.fit(data, num_neighbors: 4, tree_init?: false, key: Nx.Random.key(1))

      assert_all_close(
        model.nearest_neighbors,
        Nx.tensor([[0, 1, 2, -1], [1, 0, 2, -1], [2, 0, 1, -1]])
      )

      assert_all_close(
        model.distances,
        Nx.tensor([
          [0.0, 1.0, 9.0, :infinity],
          [0.0, 1.0, 10.0, :infinity],
          [0.0, 9.0, 10.0, :infinity]
        ])
      )
    end
  end

  # Every point is its own nearest neighbor, at distance 0.
  defp exact_neighbors(data, num_neighbors, metric) do
    distances =
      apply(Scholar.Metrics.Distance, metric, [
        Nx.new_axis(data, 1),
        Nx.new_axis(data, 0),
        [axes: [-1]]
      ])

    distances = Nx.put_diagonal(distances, Nx.broadcast(0.0, {Nx.axis_size(data, 0)}))
    indices = Nx.argsort(distances, axis: 1, stable: true)[[.., 0..(num_neighbors - 1)]]
    {indices, Nx.take_along_axis(distances, indices, axis: 1)}
  end
end
