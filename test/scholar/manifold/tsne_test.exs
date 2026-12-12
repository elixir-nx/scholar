defmodule Scholar.Manifold.TSNETest do
  use Scholar.Case, async: true
  alias Scholar.Manifold.TSNE
  doctest TSNE

  defp key do
    Nx.Random.key(42)
  end

  defp x do
    Nx.tensor([
      [
        -8.73180761,
        -17.31599354,
        -10.76061306,
        44.89164949,
        3.12358324,
        -12.12349236
      ],
      [
        7.64626495,
        18.55374334,
        3.87725984,
        -6.99299854,
        -9.36734843,
        4.55923917
      ],
      [
        20.09781323,
        8.68550196,
        8.43256455,
        -19.15829538,
        31.40440792,
        6.06427556
      ],
      [
        10.63844377,
        12.75106034,
        1.43716746,
        22.80253916,
        -30.5268915,
        9.39948666
      ],
      [
        4.86846911,
        -28.12055241,
        -6.08674611,
        17.03477114,
        6.65227597,
        -32.9099819
      ],
      [
        -6.85085101,
        -16.87612764,
        -11.54632153,
        -51.06982144,
        -6.74068325,
        8.01699475
      ],
      [
        5.54656739,
        38.3957026,
        24.36609113,
        6.97242576,
        30.16740117,
        -28.33044809
      ],
      [
        -9.46902188,
        -28.02162129,
        37.34167044,
        -5.5330473,
        2.98759518,
        -19.68337166
      ],
      [
        8.7946142,
        0.15558464,
        0.47478064,
        26.20112788,
        47.17380434,
        19.2504862
      ],
      [
        -9.549788,
        7.08735882,
        30.68402683,
        31.23933105,
        4.33932039,
        11.94982724
      ]
    ])
  end

  defp x_wide do
    Nx.tensor([[1, 2, 3, 1], [2, 56, 2, 4]])
  end

  defp first_update(x, opts \\ []) do
    opts = Keyword.merge([num_components: 1, perplexity: 2, num_iters: 3, key: key()], opts)
    TSNE.fit(x, opts)
  end

  test "the first update excludes self-pairs from both probability distributions" do
    x = Nx.f64([[0], [1], [3], [6]])

    # Solve for one bit of entropy over the three neighbors of each point,
    # then take one gradient step from the standardized PCA projection.
    expected = Nx.f64([[0.25971135], [0.16036774], [-0.08209443], [-0.33798466]])
    result = Nx.Defn.jit_apply(&first_update/1, [x])

    assert Nx.type(result) == {:f, 64}
    assert_all_close(result, expected, atol: 1.0e-5, rtol: 0)
  end

  test "keeps the bandwidth that meets the target perplexity" do
    x = Nx.f64([[0], [1], [3], [6]])

    # At this scale the first row reaches perplexity 2 at the first midpoint.
    scaled = Nx.multiply(x, 3222.13)
    assert_all_close(first_update(scaled), first_update(x), atol: 1.0e-5, rtol: 0)
  end

  test "coincident neighbors are distinct from self-pairs" do
    x = Nx.f64([[0], [0], [0], [6]])
    expected = Nx.f64([[0.15390233], [0.15390233], [0.15390233], [-0.46170699]])
    assert_all_close(first_update(x, perplexity: 1), expected, atol: 1.0e-5, rtol: 0)
  end

  test "requires a neighbor" do
    assert_raise ArgumentError, "t-SNE requires at least two samples", fn ->
      TSNE.fit(Nx.tensor([[1, 2]]), init: :random, key: key())
    end
  end

  test "all default params" do
    {x, _} = Nx.Random.normal(key(), shape: {32, 4}, type: :f64)
    embedding = TSNE.fit(x, key: key())

    # Pairwise forces cancel, so the centered initialization stays centered.
    assert Nx.shape(embedding) == {32, 2}
    assert_all_close(Nx.mean(embedding, axes: [0]), Nx.f64([0, 0]), atol: 1.0e-8)
    assert Nx.to_number(Nx.variance(embedding)) > 0
  end

  test "two samples have only each other as neighbors" do
    embedding = TSNE.fit(x_wide(), perplexity: 1, exaggeration: 1.0, key: key())

    # P and Q both put half their mass on each ordered pair. The gradient is zero.
    assert_all_close(Nx.abs(embedding), Nx.tensor([[1.0e-4, 0.0], [1.0e-4, 0.0]]), atol: 1.0e-8)
  end

  test "non-default num_components" do
    embedding = TSNE.fit(x(), num_components: 3, perplexity: 5, num_iters: 3, key: key())

    assert Nx.shape(embedding) == {10, 3}
    assert_all_close(embedding[0], Nx.tensor([0.14200315, 0.11443196, -0.01665626]))
  end

  test "non-default learning_rate" do
    x = Nx.f64([[0], [1], [3], [6]])
    expected = Nx.f64([[0.05185498], [0.03202118], [-0.01640143], [-0.06747473]])
    assert_all_close(first_update(x, learning_rate: 100), expected, atol: 1.0e-5, rtol: 0)
  end

  test "separates two groups after early exaggeration" do
    x = Nx.f64([[-10], [-9], [-8], [8], [9], [10]])

    embedding =
      TSNE.fit(x,
        num_components: 1,
        perplexity: 2,
        learning_rate: 0.1,
        num_iters: 333,
        key: key()
      )

    {left, right} = Nx.split(embedding, 3)
    assert Nx.to_number(Nx.abs(Nx.subtract(Nx.mean(left), Nx.mean(right)))) > 4
    assert Nx.to_number(Nx.standard_deviation(left)) < 0.01
    assert Nx.to_number(Nx.standard_deviation(right)) < 0.01
  end

  test "random initialization is reproducible with the same key" do
    fit = fn key -> TSNE.fit(x(), init: :random, perplexity: 5, num_iters: 3, key: key) end
    embedding = fit.(key())

    assert_all_close(embedding, fit.(key()))
    refute Nx.to_number(Nx.all_close(embedding, fit.(Nx.Random.key(43)))) == 1
  end

  test "non-default metric" do
    x = Nx.f64([[0], [1], [3], [6]])
    expected = Nx.f64([[0.26890908], [0.13162177], [-0.04132865], [-0.35920220]])
    assert_all_close(first_update(x, metric: :chebyshev), expected, atol: 1.0e-5, rtol: 0)
  end

  test "non-default exaggeration" do
    x = Nx.f64([[0], [1], [3], [6]])
    expected = Nx.f64([[0.07680349], [0.04812551], [-0.02892917], [-0.09599983]])
    assert_all_close(first_update(x, exaggeration: 4.5), expected, atol: 1.0e-5, rtol: 0)
  end
end
