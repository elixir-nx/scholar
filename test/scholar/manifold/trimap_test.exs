defmodule Scholar.Manifold.TrimapTest do
  use Scholar.Case, async: true
  alias Scholar.Manifold.Trimap
  doctest Trimap

  describe "transform" do
    test "keeps velocity and gain separate across updates" do
      initial = Nx.f64([[0, 0], [1, 0], [0, 2], [3, 0]])

      transform = fn x, embeddings ->
        Trimap.transform(x,
          key: Nx.Random.key(42),
          init_embeddings: embeddings,
          triplets: Nx.tensor([[0, 1, 2]]),
          weights: Nx.f64([1]),
          learning_rate: 0.1,
          num_iters: 2
        )
      end

      result = Nx.Defn.jit_apply(transform, [Nx.iota({4, 2}), initial])

      # Two steps on a / (a + b), where a and b are 1 plus the squared
      # distances to the inlier and outlier. The fourth point has zero gradient.
      expected =
        Nx.f64([
          [0.23526374, -0.17035623],
          [0.76912635, -0.00998069],
          [-0.00313578, 2.18432920],
          [3, 0]
        ])

      assert Nx.type(result) == {:f, 64}
      assert_all_close(result, expected, atol: 1.0e-7, rtol: 0)
    end

    test "non default num_inliers and num_outliers" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1
        )

      expected =
        Nx.tensor([
          [10.3155674, 0.0],
          [9.0475885, 0.0],
          [7.8603412, 0.0],
          [3.7229413, 0.0],
          [-0.949108, 0.0],
          [-2.8833422, 0.0],
          [-3.4980038, 0.0],
          [-6.6218059, 0.0],
          [-8.0153808, 0.0],
          [-8.9787978, 0.0]
        ])

      assert_pca_embedding(res, expected)
    end

    test "non default num_random, weight_temp, and learning_rate" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          num_random: 5,
          weight_temp: 0.1,
          learning_rate: 0.3
        )

      expected =
        Nx.tensor([
          [14.7690192, 0.0],
          [12.9104154, 0.0],
          [11.1541793, 0.0],
          [6.7948422, 0.0],
          [0.2893997, 0.0],
          [-3.6428356, 0.0],
          [-5.6332883, 0.0],
          [-10.2210933, 0.0],
          [-12.8645987, 0.0],
          [-13.6171648, 0.0]
        ])

      assert_pca_embedding(res, expected)
    end

    test "non default num_iters and init_embedding_type" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          num_iters: 100,
          init_embedding_type: 1
        )

      expected =
        Nx.tensor([
          [2.3704014, 2.232544],
          [2.1983138, 1.8131359],
          [2.0089125, 1.4108134],
          [1.3546867, 0.5703419],
          [0.0115229, -0.3753369],
          [-0.704993, -0.8063977],
          [-0.7495326, -0.8674405],
          [-1.750518, -1.171035],
          [-2.4150377, -1.3736217],
          [-2.5333479, -1.3505449]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end

    test "passed precomputed triplets and weights" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)
      triplets = Nx.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 0], [4, 0, 1]])
      weights = Nx.tensor([1.0, 1.0, 1.0, 1.0, 1.0])

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          triplets: triplets,
          weights: weights
        )

      expected =
        Nx.tensor([
          [10.3273513, 0.0],
          [10.3632979, 0.0],
          [5.280693, 0.0],
          [-9.970602, 0.0],
          [-14.8201417, 0.0],
          [-0.0734847, 0.0],
          [-0.2204541, 0.0],
          [-0.3674234, 0.0],
          [-0.5143928, 0.0],
          [-0.6613621, 0.0]
        ])

      assert_pca_embedding(res, expected)
    end

    test "passed initial_embedding" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)

      init_embeddings =
        Nx.tensor([
          [1.0, 1.0],
          [2.0, 2.0],
          [3.0, 3.0],
          [4.0, 4.0],
          [5.0, 5.0],
          [6.0, 6.0],
          [7.0, 7.0],
          [8.0, 8.0],
          [9.0, 9.0],
          [10.0, 10.0]
        ])

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          init_embeddings: init_embeddings
        )

      expected =
        Nx.tensor([
          [-2.0559913, -2.0559913],
          [-1.1449239, -1.1449239],
          [-0.2789989, -0.2789989],
          [2.7573924, 2.7573924],
          [6.1873618, 6.1873618],
          [7.5903268, 7.5903268],
          [8.0331956, 8.0331956],
          [10.3170819, 10.3170819],
          [11.3204206, 11.3204206],
          [12.0123198, 12.0123198]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end

    test "metric set to euclidean" do
      x = Nx.iota({10, 6})
      key = Nx.Random.key(42)

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          knn_algorithm: :brute
        )

      expected =
        Nx.tensor([
          [10.3155674, 0.0],
          [9.0475885, 0.0],
          [7.8603412, 0.0],
          [3.7229413, 0.0],
          [-0.949108, 0.0],
          [-2.8833422, 0.0],
          [-3.4980038, 0.0],
          [-6.6218059, 0.0],
          [-8.0153808, 0.0],
          [-8.9787978, 0.0]
        ])

      assert_pca_embedding(res, expected)
    end

    test "inputs with more than 100 features are reduced to their principal components" do
      key = Nx.Random.key(42)
      {x, _} = Nx.Random.uniform(Nx.Random.key(11), shape: {30, 105}, type: :f64)

      # 30 points span at most 30 components, so the reduction keeps all of u * s
      {u, s, _vt} = Nx.LinAlg.svd(Nx.subtract(x, Nx.mean(x, axes: [0])), full_matrices?: false)
      projection = Nx.multiply(u, s)

      opts = [num_components: 2, key: key, num_inliers: 3, num_outliers: 2, num_iters: 10]

      # everything downstream, the default initialization included, must see the
      # projection rather than the original features
      assert_all_close(
        Trimap.transform(x, opts),
        Trimap.transform(
          projection,
          opts ++ [init_embeddings: Nx.multiply(0.01, projection[[.., 0..1]])]
        )
      )
    end

    test "three points" do
      key = Nx.Random.key(42)
      {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {3, 4})

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 1,
          num_outliers: 1,
          num_random: 1,
          num_iters: 100
        )

      expected =
        Nx.tensor([
          [-0.2839452, -0.0252452],
          [1.8824542, 0.2292848],
          [-1.598509, -0.1981536]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end

    test "four points" do
      key = Nx.Random.key(42)
      {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {4, 4})

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 1,
          num_outliers: 2,
          num_random: 1,
          num_iters: 100
        )

      expected =
        Nx.tensor([
          [-0.612257, -0.0671309],
          [0.3568411, 0.0566028],
          [2.064728, 0.2830097],
          [-1.8093121, -0.2636818]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end

    test "num_random set to zero" do
      key = Nx.Random.key(42)
      {x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {10, 6})

      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 1,
          num_random: 0,
          num_iters: 100
        )

      expected =
        Nx.tensor([
          [2.250294, -0.5272117],
          [0.9221837, 1.4320566],
          [-1.2374865, 0.363661],
          [1.3044496, 1.1536698],
          [0.4281155, -1.9475116],
          [-0.790177, -0.6092154],
          [-0.9900375, 0.912979],
          [-1.9311181, -0.2464731],
          [2.27379, -0.0387394],
          [-2.2308768, -0.3961402]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end

    test "outlier sampling that has to retry" do
      key = Nx.Random.key(42)
      {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {10, 3})

      # 6 outliers per anchor out of the 6 points outside its neighborhood, so the
      # first draw always collides and rejection sampling has to resample
      res =
        Trimap.transform(x,
          num_components: 2,
          key: key,
          num_inliers: 3,
          num_outliers: 2,
          num_random: 2,
          num_iters: 100
        )

      expected =
        Nx.tensor([
          [0.3552729, -0.4908962],
          [1.2944303, 0.5480655],
          [-1.4034607, 0.2905893],
          [-0.2057289, -0.6567942],
          [0.0474848, -0.7902321],
          [1.1976056, 0.2544288],
          [-0.630653, 0.2889915],
          [1.022225, 0.927526],
          [-1.5912402, 0.4628249],
          [-0.0552391, -0.8345034]
        ])

      assert_all_close(res, expected, atol: 1.0e-3, rtol: 1.0e-3)
    end
  end

  # The rank-one input has a single nonzero PCA axis. Its sign can flip
  # across SVD implementations, so align the entire embedding in one step.
  defp assert_pca_embedding(result, expected) do
    aligned = Nx.multiply(result, Nx.sign(result[0][0]))
    assert_all_close(aligned, expected, atol: 1.0e-3, rtol: 1.0e-3)
  end

  describe "errors" do
    test "invalid num_inliers" do
      x = Nx.iota({2, 6})
      key = Nx.Random.key(42)

      assert_raise ArgumentError,
                   "Number of points must be greater than 2",
                   fn ->
                     Scholar.Manifold.Trimap.transform(x,
                       num_components: 2,
                       key: key,
                       num_inliers: 10,
                       num_outliers: 1
                     )
                   end
    end

    test "triplets and weights with wrong sizes" do
      x = Nx.iota({5, 6})
      key = Nx.Random.key(42)
      triplets = Nx.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 0], [4, 0, 1]])
      weights = Nx.broadcast(1.0, Nx.shape(triplets))

      assert_raise ArgumentError,
                   "Triplets and weights must be either not initialized or have the same
      size of axis zero and rank of triplets must be 2 and rank of weights must be 1",
                   fn ->
                     Trimap.transform(x,
                       num_components: 2,
                       key: key,
                       num_inliers: 3,
                       num_outliers: 1,
                       triplets: triplets,
                       weights: weights
                     )
                   end
    end

    test "num_inliers times num_outliers larger than the pool of non-neighbors" do
      x = Nx.iota({20, 6})
      key = Nx.Random.key(42)

      assert_raise ArgumentError,
                   "num_inliers * num_outliers must be at most 16, the number of points " <>
                     "outside an anchor's own neighborhood, got: 18",
                   fn ->
                     Trimap.transform(x,
                       num_components: 2,
                       key: key,
                       num_inliers: 3,
                       num_outliers: 6
                     )
                   end
    end

    test "init_embeddings with the wrong number of columns" do
      x = Nx.iota({20, 6})
      key = Nx.Random.key(42)
      {init_embeddings, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {20, 3})

      assert_raise ArgumentError,
                   "init_embeddings must have num_components (2) columns, got: 3",
                   fn ->
                     Trimap.transform(x,
                       num_components: 2,
                       key: key,
                       num_inliers: 3,
                       num_outliers: 1,
                       init_embeddings: init_embeddings
                     )
                   end
    end
  end
end
