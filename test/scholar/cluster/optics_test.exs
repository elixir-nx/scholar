defmodule Scholar.Cluster.OPTICSTest do
  use Scholar.Case, async: true

  alias Scholar.Cluster.OPTICS
  doctest OPTICS

  # Expected values from scikit-learn 1.6.1 on this data.
  defp x, do: Nx.tensor([[1, 2], [2, 5], [3, 6], [8, 7], [8, 8], [7, 3]], type: :f64)

  test "fit/2 returns the reachability graph" do
    model = OPTICS.fit(x(), eps: 4.5, min_samples: 2)

    assert model.ordering == Nx.tensor([0, 1, 2, 5, 3, 4], type: :s32)
    assert model.predecessor == Nx.tensor([-1, 0, 1, 5, 3, 2], type: :s32)

    assert_all_close(
      model.core_distances,
      Nx.tensor([3.16227766, 1.41421356, 1.41421356, 1.0, 1.0, 4.12310563], type: :f64)
    )

    assert_all_close(
      model.reachability,
      Nx.tensor([:infinity, 3.16227766, 1.41421356, 4.12310563, 1.0, 5.0], type: :f64)
    )
  end

  test "fit/2 caps the reachability graph at max_eps" do
    model = OPTICS.fit(x(), max_eps: 2, min_samples: 2)

    assert model.labels == Nx.tensor([-1, 0, 0, 1, 1, -1], type: :s32)

    assert_all_close(
      model.core_distances,
      Nx.tensor([:infinity, 1.41421356, 1.41421356, 1.0, 1.0, :infinity], type: :f64)
    )

    assert_all_close(
      model.reachability,
      Nx.tensor([:infinity, :infinity, 1.41421356, :infinity, 1.0, :infinity], type: :f64)
    )
  end

  test "fit/2 uses the given metric" do
    x = Nx.tensor([[0, 0], [1, 1], [2, 2], [3, 3], [10, 0], [11, 1], [12, 2], [13, 3]])

    # The Manhattan distance between neighboring points is 2, which is
    # above eps, so every point is noise (as in scikit-learn).
    model = OPTICS.fit(x, min_samples: 2, eps: 1.9, metric: {:minkowski, 1})
    assert model.labels == Nx.tensor([-1, -1, -1, -1, -1, -1, -1, -1], type: :s32)

    model =
      OPTICS.fit(x, min_samples: 2, eps: 1.9, algorithm: :kd_tree, metric: {:minkowski, 1})

    assert model.labels == Nx.tensor([-1, -1, -1, -1, -1, -1, -1, -1], type: :s32)
  end

  test "fit/2 computes the reachability graph with the given metric" do
    model = OPTICS.fit(x(), eps: 4.5, min_samples: 2, metric: {:minkowski, 1})

    assert model.labels == Nx.tensor([0, 0, 0, 1, 1, -1], type: :s32)

    assert_all_close(
      model.core_distances,
      Nx.tensor([4.0, 2.0, 2.0, 1.0, 1.0, 5.0], type: :f64)
    )

    assert_all_close(
      model.reachability,
      Nx.tensor([:infinity, 4.0, 2.0, 6.0, 1.0, 5.0], type: :f64)
    )
  end

  test "fit/2 labels more than 128 clusters" do
    # 300 pairs of close points, with the pairs far apart from each other.
    num_clusters = 300
    centers = Nx.multiply(Nx.iota({num_clusters, 1}, type: :f32), 10)
    points = Nx.concatenate([centers, Nx.add(centers, 0.5)])
    x = Nx.concatenate([points, Nx.broadcast(0.0, {2 * num_clusters, 1})], axis: 1)

    labels = OPTICS.fit(x, min_samples: 2, eps: 1).labels

    expected = Nx.iota({num_clusters}, type: :s32)
    assert labels == Nx.concatenate([expected, expected])
  end
end
