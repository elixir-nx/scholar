defmodule Scholar.Linear.SVMTest do
  use Scholar.Case, async: true
  alias Scholar.Linear.SVM
  doctest SVM

  test "Iris Data Set - multinomial classification svm test" do
    {x_train, x_test, y_train, y_test} = iris_data()

    loss_fn = fn y_pred, y_true ->
      Scholar.Linear.SVM.hinge_loss(y_pred, y_true, c: 1.0, margin: 1)
    end

    optimizer = Polaris.Optimizers.adam(learning_rate: 0.1)
    model = SVM.fit(x_train, y_train, num_classes: 3, loss_fn: loss_fn, optimizer: optimizer)
    res = SVM.predict(model, x_test)

    accuracy = Scholar.Metrics.Classification.accuracy(res, y_test)

    assert Nx.greater_equal(accuracy, 0.96) == Nx.u8(1)
  end

  test "test column target" do
    {x_train, x_test, y_train, y_test} = iris_data()

    loss_fn = fn y_pred, y_true ->
      Scholar.Linear.SVM.hinge_loss(y_pred, y_true, c: 1.0, margin: 1)
    end

    opts = [
      num_classes: 3,
      loss_fn: loss_fn,
      optimizer: Polaris.Optimizers.adam(learning_rate: 0.1)
    ]

    col_model = SVM.fit(x_train, y_train |> Nx.new_axis(-1), opts)
    res = SVM.predict(col_model, x_test)

    model = SVM.fit(x_train, y_train, opts)

    accuracy = Scholar.Metrics.Classification.accuracy(res, y_test)

    assert Nx.greater_equal(accuracy, 0.96) == Nx.u8(1)
    assert model == col_model
  end

  test "separates classes when the data is not centered" do
    x = Nx.tensor([[1.0, 2.0], [2.0, 1.0], [2.0, 3.0], [8.0, 9.0], [9.0, 8.0], [9.0, 10.0]])
    y = Nx.tensor([0, 0, 0, 1, 1, 1])

    model = SVM.fit(x, y, num_classes: 2)

    assert_all_close(SVM.predict(model, x), y)
  end

  test "hinge_loss penalizes samples of the other classes" do
    y_pred = Nx.tensor([-2.0, 0.5, 3.0, 0.25])
    y_true = Nx.tensor([0, 0, 1, 1])

    # 4 * sklearn.metrics.hinge_loss([0, 0, 1, 1], [-2.0, 0.5, 3.0, 0.25])
    assert_all_close(SVM.hinge_loss(y_pred, y_true, c: 1.0, margin: 1), 2.25)
  end

  test "test fit 2 columned y data" do
    {x_train, _, y_train, _} = iris_data()

    loss_fn = fn y_pred, y_true ->
      Scholar.Linear.SVM.hinge_loss(y_pred, y_true, c: 1.0, margin: 150)
    end

    y_train = Nx.new_axis(y_train, -1)

    y_train =
      Nx.concatenate([y_train, y_train], axis: 1)

    message =
      "Scholar.Linear.SVM expected y to have shape {n_samples}, got tensor with shape: #{inspect(Nx.shape(y_train))}"

    assert_raise ArgumentError,
                 message,
                 fn -> SVM.fit(x_train, y_train, num_classes: 3, loss_fn: loss_fn) end
  end
end
