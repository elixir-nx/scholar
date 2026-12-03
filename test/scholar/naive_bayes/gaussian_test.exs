defmodule Scholar.NaiveBayes.GaussianTest do
  use Scholar.Case, async: true
  alias Scholar.NaiveBayes.Gaussian
  doctest Gaussian

  describe "joint log probability" do
    test "keeps finite log densities for large f64 variances and residuals" do
      # The normalization and the quadratic term can overflow independently.
      model =
        Gaussian.fit(Nx.f64([[-1], [1], [-1], [1]]), Nx.tensor([0, 0, 1, 1]), num_classes: 2)

      model = %{model | var: Nx.f64([[1.0e300], [1.0e308]])}
      x = Nx.f64([[0], [1.0e155]])
      prior = Nx.f64(:math.log(0.5))

      expected =
        Nx.add(
          Nx.f64([
            [-346.3067024823115, -355.5170428542877],
            [-5_000_000_346.306703, -405.5170428542877]
          ]),
          prior
        )

      assert_all_close(Gaussian.predict_joint_log_probability(model, x), expected,
        atol: 1.0e-12,
        rtol: 1.0e-14
      )
    end

    test "scales opposite large observations and means before taking their difference" do
      model =
        Gaussian.fit(Nx.f64([[-1], [1]]), Nx.tensor([0, 0]), num_classes: 1)

      model = %{model | theta: Nx.f64([[-9.1e307]]), var: Nx.f64([[1.0e308]])}
      result = Gaussian.predict_joint_log_probability(model, Nx.f64([[9.1e307]]))
      assert_all_close(result, Nx.f64([[-1.6562e308]]), atol: 0.0, rtol: 1.0e-14)
    end
  end

  describe "fit" do
    test "fit test - all default options" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])

      model = Gaussian.fit(x, y, num_classes: 4)

      assert model.theta ==
               Nx.tensor([
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                 [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
               ])

      expected_var =
        Nx.tensor([
          [7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08],
          [1.44e+02, 1.44e+02, 1.44e+02, 1.44e+02, 1.44e+02, 1.44e+02],
          [7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08],
          [7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08, 7.20e-08]
        ])

      assert_all_close(model.var, expected_var)

      assert model.class_priors == Nx.tensor([0.2, 0.4, 0.2, 0.2])
      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([1.0, 2.0, 1.0, 1.0])
    end

    test "fit test - :var_smoothing set to a different value" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])

      model = Gaussian.fit(x, y, num_classes: 4, var_smoothing: 1.0e-8)

      assert model.theta ==
               Nx.tensor([
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                 [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
               ])

      expected_var =
        Nx.tensor([
          [
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7
          ],
          [144.0, 144.0, 144.0, 144.0, 144.0, 144.0],
          [
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7
          ],
          [
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7,
            7.200000027296483e-7
          ]
        ])

      assert_all_close(model.var, expected_var)

      assert model.class_priors == Nx.tensor([0.2, 0.4, 0.2, 0.2])
      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([1.0, 2.0, 1.0, 1.0])
    end

    test "fit test - :sample_weights are not equal and set as a list" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])

      model = Gaussian.fit(x, y, num_classes: 4, sample_weights: [1.5, 4, 2, 7, 4])

      expected_theta =
        Nx.tensor([
          [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
          [
            17.454545974731445,
            18.454545974731445,
            19.454545974731445,
            20.454545974731445,
            21.454545974731445,
            22.454545974731445
          ],
          [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
          [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
        ])

      assert_all_close(model.theta, expected_theta)

      expected_var =
        Nx.tensor([
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ]
        ])

      assert_all_close(model.var, expected_var)

      expected_class_priors =
        Nx.tensor([
          0.10810811072587967,
          0.29729729890823364,
          0.21621622145175934,
          0.37837839126586914
        ])

      assert_all_close(model.class_priors, expected_class_priors)

      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([2.0, 5.5, 4.0, 7.0])
    end

    test "fit test - :sample_weights are not equal and set as a tensor" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])

      model =
        Gaussian.fit(x, y,
          num_classes: 4,
          sample_weights: Nx.tensor([1.5, 4, 2, 7, 4])
        )

      expected_theta =
        Nx.tensor([
          [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
          [
            17.454545974731445,
            18.454545974731445,
            19.454545974731445,
            20.454545974731445,
            21.454545974731445,
            22.454545974731445
          ],
          [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
          [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
        ])

      assert_all_close(model.theta, expected_theta)

      expected_var =
        Nx.tensor([
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203,
            114.24793243408203
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ]
        ])

      assert_all_close(model.var, expected_var)

      expected_class_priors =
        Nx.tensor([
          0.10810811072587967,
          0.29729729890823364,
          0.21621622145175934,
          0.37837839126586914
        ])

      assert_all_close(model.class_priors, expected_class_priors)

      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([2.0, 5.5, 4.0, 7.0])
    end

    test "fit test - :priors are set as a list" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])
      priors = [0.15, 0.25, 0.4, 0.2]

      model = Gaussian.fit(x, y, num_classes: 4, priors: priors)

      assert model.theta ==
               Nx.tensor([
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                 [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
               ])

      expected_var =
        Nx.tensor([
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [144.0, 144.0, 144.0, 144.0, 144.0, 144.0],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ]
        ])

      assert_all_close(model.var, expected_var)

      assert model.class_priors == Nx.tensor(priors)

      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([1.0, 2.0, 1.0, 1.0])
    end

    test "fit test - :priors are set as a tensor" do
      x = Nx.iota({5, 6})
      y = Nx.tensor([1, 2, 0, 3, 1])
      priors = Nx.tensor([0.15, 0.25, 0.4, 0.2])

      model = Gaussian.fit(x, y, num_classes: 4, priors: priors)

      assert model.theta ==
               Nx.tensor([
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                 [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                 [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
               ])

      expected_var =
        Nx.tensor([
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [144.0, 144.0, 144.0, 144.0, 144.0, 144.0],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ],
          [
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8,
            7.199999885187935e-8
          ]
        ])

      assert_all_close(model.var, expected_var)

      assert model.class_priors == Nx.tensor(priors)

      assert model.classes == Nx.tensor([0, 1, 2, 3])
      assert model.class_count == Nx.tensor([1.0, 2.0, 1.0, 1.0])
    end
  end

  describe "posterior probabilities" do
    test "normalizes equal tail likelihoods independently for each sample" do
      for type <- [:f32, :f64] do
        x = Nx.tensor([[-1], [1], [-1], [1]], type: type)
        model = Gaussian.fit(x, Nx.tensor([0, 0, 1, 1]), num_classes: 2)
        samples = Nx.tensor([[0], [50], [100_000]], type: type)

        assert_all_close(Gaussian.predict_probability(model, samples), Nx.broadcast(0.5, {3, 2}))

        assert_all_close(
          Gaussian.predict_log_probability(model, samples),
          Nx.broadcast(:math.log(0.5), {3, 2})
        )
      end
    end

    test "ignores zero-prior classes when choosing the centering offset" do
      x = Nx.tensor([[-1], [1], [99999], [100_001]], type: :f32)
      model = Gaussian.fit(x, Nx.tensor([0, 0, 1, 1]), num_classes: 2, priors: [1.0, 0.0])
      scores = Gaussian.predict_probability(model, Nx.tensor([[100_000]]))
      assert_all_close(scores, Nx.tensor([[1.0, 0.0]]))
    end

    test "retains variances and priors when the quadratic terms share a large offset" do
      x = Nx.f32([[999_999], [1_000_001], [1_999_998], [2_000_002]])

      model =
        Gaussian.fit(x, Nx.tensor([0, 0, 1, 1]),
          num_classes: 2,
          priors: [0.25, 0.75],
          var_smoothing: 0.0
        )

      # Both classes are one million standard deviations away.
      # The posterior odds are (0.25 / 1) : (0.75 / 2).
      samples = Nx.f32([[0]])
      assert_all_close(Gaussian.predict_probability(model, samples), Nx.f32([[0.4, 0.6]]))
    end

    test "retains a small likelihood difference with a large common normalizer" do
      x = Nx.broadcast(Nx.f32([[-1024], [1024], [-1023.5], [1024.5]]), {4, 256})
      model = Gaussian.fit(x, Nx.tensor([0, 0, 1, 1]), num_classes: 2, var_smoothing: 0.0)
      samples = Nx.broadcast(0.0, {1, 256})

      # Each feature contributes 0.5 * (0.5 / 1024)^2 to the log odds.
      p = 1 / (1 + :math.exp(-1 / 32768))

      assert_all_close(Gaussian.predict_probability(model, samples), Nx.f32([[p, 1 - p]]),
        atol: 1.0e-7,
        rtol: 0.0
      )
    end

    test "retains unequal priors when both log likelihoods have a large common offset" do
      x = Nx.tensor([[-1], [1], [-1], [1]], type: :f32)
      model = Gaussian.fit(x, Nx.tensor([0, 0, 1, 1]), num_classes: 2, priors: [0.25, 0.75])
      samples = Nx.tensor([[100_000]], type: :f32)

      assert_all_close(Gaussian.predict_probability(model, samples), Nx.tensor([[0.25, 0.75]]))
      assert Nx.to_flat_list(Gaussian.predict(model, samples)) == [1]
    end
  end

  describe "errors" do
    test "wrong input rank" do
      assert_raise ArgumentError,
                   "wrong input rank. Expected x to be rank 2 got: 1",
                   fn ->
                     Gaussian.fit(
                       Nx.tensor([1, 2, 5, 8]),
                       Nx.tensor([1, 2, 3, 4]),
                       num_classes: 4
                     )
                   end
    end

    test "wrong target rank" do
      assert_raise ArgumentError,
                   "wrong target rank. Expected target to be rank 1 got: 2",
                   fn ->
                     Gaussian.fit(
                       Nx.tensor([[1, 2, 5, 8]]),
                       Nx.tensor([[1, 2, 3, 4]]),
                       num_classes: 4
                     )
                   end
    end

    test "wrong input shape" do
      assert_raise ArgumentError,
                   "wrong input shape. Expected x to have the same first dimension as y, got: 1 for x and 4 for y",
                   fn ->
                     Gaussian.fit(
                       Nx.tensor([[1, 2, 5, 8]]),
                       Nx.tensor([1, 2, 3, 4]),
                       num_classes: 4
                     )
                   end
    end

    test "wrong prior size" do
      assert_raise ArgumentError,
                   "number of priors must match number of classes. Number of priors: 3 does not match number of classes: 2",
                   fn ->
                     Gaussian.fit(
                       Nx.tensor([[1, 2, 5, 8], [2, 5, 7, 3]]),
                       Nx.tensor([1, 0]),
                       num_classes: 2,
                       priors: [0.4, 0.4, 0.2]
                     )
                   end
    end

    test "wrong sample_weights size" do
      assert_raise ArgumentError,
                   "number of weights must match number of samples. Number of weights: 3 does not match number of samples: 2",
                   fn ->
                     Gaussian.fit(
                       Nx.tensor([[1, 2, 5, 8], [2, 5, 7, 3]]),
                       Nx.tensor([1, 0]),
                       num_classes: 2,
                       sample_weights: [0.4, 0.4, 0.2]
                     )
                   end
    end

    test "wrong input shape in training process" do
      assert_raise ArgumentError,
                   "wrong input shape. Expected x to have the same second dimension as the data for fitting process, got: 3 for x and 4 for training data",
                   fn ->
                     model =
                       Gaussian.fit(
                         Nx.tensor([[1, 2, 5, 8], [1, 3, 5, 2]]),
                         Nx.tensor([0, 1]),
                         num_classes: 2
                       )

                     Gaussian.predict(model, Nx.tensor([[1, 4, 2]]))
                   end
    end
  end
end
