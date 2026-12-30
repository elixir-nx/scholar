defmodule Scholar.MixProject do
  use Mix.Project

  @source_url "https://github.com/elixir-nx/scholar"
  @version "0.5.0"

  def project do
    [
      app: :scholar,
      name: "Scholar",
      version: @version,
      elixir: "~> 1.17",
      elixirc_paths: elixirc_paths(Mix.env()),
      deps: deps(),
      docs: &docs/0,
      package: package()
    ]
  end

  defp elixirc_paths(:test), do: ["lib", "test/support"]
  defp elixirc_paths(_), do: ["lib"]

  def application do
    [
      extra_applications: [:logger]
    ]
  end

  defp deps do
    [
      {:ex_doc, "~> 0.34", only: :docs},
      {:nx, "~> 1.0"},
      {:nimble_options, "~> 0.5.2 or ~> 1.0"},
      {:exla, ">= 0.0.0", only: :test},
      {:polaris, "~> 0.2"},
      {:benchee, "~> 1.0", only: :dev},
      {:scidata, "~> 0.1.11", only: :test}
    ]
  end

  defp package do
    [
      maintainers: ["Mateusz Słuszniak", "Krsto Proroković"],
      description: "Traditional machine learning on top of Nx",
      licenses: ["Apache-2.0"],
      links: %{"GitHub" => @source_url}
    ]
  end

  defp docs do
    [
      main: "readme",
      source_url: @source_url,
      assets: %{"notebooks/files" => "files"},
      logo: "images/scholar_simplified.png",
      extra_section: "Guides",
      extras: [
        "README.md",
        "guides/cheatsheets/scholar.cheatmd",
        "guides/cheatsheets/scikit_learn_scholar.cheatmd",
        "notebooks/cv_gradient_boosting_tree.livemd",
        # "notebooks/hierarchical_clustering.livemd",
        "notebooks/k_means.livemd",
        "notebooks/k_nearest_neighbors.livemd",
        "notebooks/linear_regression.livemd",
        "notebooks/manifold_learning.livemd",
        "notebooks/mds.livemd",
        "notebooks/nearest_neighbors.livemd"
      ],
      groups_for_extras: [
        Cheatsheets: ~r"^guides/cheatsheets/",
        Notebooks: ~r"^notebooks/"
      ],
      groups_for_modules: [
        "Linear models": [
          Scholar.Linear.BayesianRidgeRegression,
          Scholar.Linear.ElasticNet,
          Scholar.Linear.IsotonicRegression,
          Scholar.Linear.Lasso,
          Scholar.Linear.LinearRegression,
          Scholar.Linear.LogisticRegression,
          Scholar.Linear.PolynomialRegression,
          Scholar.Linear.RidgeRegression,
          Scholar.Linear.SVM
        ],
        "Naive Bayes": [
          Scholar.NaiveBayes.Bernoulli,
          Scholar.NaiveBayes.Categorical,
          Scholar.NaiveBayes.Complement,
          Scholar.NaiveBayes.Gaussian,
          Scholar.NaiveBayes.Multinomial
        ],
        "Discriminant analysis": [
          Scholar.DiscriminantAnalysis.Linear,
          Scholar.DiscriminantAnalysis.Quadratic
        ],
        "Nearest neighbors": [
          Scholar.Neighbors.BruteKNN,
          Scholar.Neighbors.KDTree,
          Scholar.Neighbors.KNNClassifier,
          Scholar.Neighbors.KNNRegressor,
          Scholar.Neighbors.LargeVis,
          Scholar.Neighbors.NNDescent,
          Scholar.Neighbors.RadiusNNClassifier,
          Scholar.Neighbors.RadiusNNRegressor,
          Scholar.Neighbors.RandomProjectionForest
        ],
        Clustering: [
          Scholar.Cluster.AffinityPropagation,
          Scholar.Cluster.DBSCAN,
          Scholar.Cluster.GaussianMixture,
          Scholar.Cluster.HDBSCAN,
          Scholar.Cluster.Hierarchical,
          Scholar.Cluster.KMeans,
          Scholar.Cluster.MeanShift,
          Scholar.Cluster.OPTICS,
          Scholar.Cluster.SpectralClustering
        ],
        Decomposition: [
          Scholar.CrossDecomposition.PLSSVD,
          Scholar.Decomposition.KernelPCA,
          Scholar.Decomposition.PCA,
          Scholar.Decomposition.TruncatedSVD
        ],
        "Manifold learning": [
          Scholar.Manifold.LargeVis,
          Scholar.Manifold.MDS,
          Scholar.Manifold.Trimap,
          Scholar.Manifold.TSNE
        ],
        Covariance: [
          Scholar.Covariance.LedoitWolf,
          Scholar.Covariance.ShrunkCovariance
        ],
        Preprocessing: [
          Scholar.FeatureExtraction.CountVectorizer,
          Scholar.Impute.KNNImputter,
          Scholar.Impute.SimpleImputer,
          Scholar.Preprocessing,
          Scholar.Preprocessing.Binarizer,
          Scholar.Preprocessing.MaxAbsScaler,
          Scholar.Preprocessing.MinMaxScaler,
          Scholar.Preprocessing.Normalizer,
          Scholar.Preprocessing.OneHotEncoder,
          Scholar.Preprocessing.OrdinalEncoder,
          Scholar.Preprocessing.RobustScaler,
          Scholar.Preprocessing.StandardScaler
        ],
        "Feature selection": [
          Scholar.FeatureSelection,
          Scholar.FeatureSelection.SelectKBest,
          Scholar.FeatureSelection.SelectPercentile,
          Scholar.FeatureSelection.VarianceThreshold
        ],
        Metrics: [
          Scholar.Metrics.Classification,
          Scholar.Metrics.Clustering,
          Scholar.Metrics.Distance,
          Scholar.Metrics.Neighbors,
          Scholar.Metrics.Ranking,
          Scholar.Metrics.Regression,
          Scholar.Metrics.Similarity
        ],
        "Model selection": [
          Scholar.ModelSelection
        ],
        Interpolation: [
          Scholar.Interpolation.BezierSpline,
          Scholar.Interpolation.CubicSpline,
          Scholar.Interpolation.Linear,
          Scholar.Interpolation.MonotonicCubicSpline
        ],
        Optimization: [
          Scholar.Optimize.BFGS,
          Scholar.Optimize.Brent,
          Scholar.Optimize.GoldenSection,
          Scholar.Optimize.NelderMead
        ],
        "Integration and statistics": [
          Scholar.Integrate,
          Scholar.Stats
        ]
      ],
      before_closing_body_tag: &before_closing_body_tag/1
    ]
  end

  defp before_closing_body_tag(:html) do
    """
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.4/dist/katex.min.css" integrity="sha384-vKruj+a13U8yHIkAyGgK1J3ArTLzrFGBbBc0tDp4ad/EyewESeXE/Iv67Aj8gKZ0" crossorigin="anonymous">
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.4/dist/katex.min.js" integrity="sha384-PwRUT/YqbnEjkZO0zZxNqcxACrXe+j766U2amXcgMg5457rve2Y7I6ZJSm2A0mS4" crossorigin="anonymous"></script>
    <link href="https://cdn.jsdelivr.net/npm/katex-copytex@1.0.2/dist/katex-copytex.min.css" rel="stylesheet" type="text/css">
    <script defer src="https://cdn.jsdelivr.net/npm/katex-copytex@1.0.2/dist/katex-copytex.min.js" crossorigin="anonymous"></script>
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.4/dist/contrib/auto-render.min.js" integrity="sha384-+VBxd3r6XgURycqtZ117nYw44OOcIax56Z4dCRWbxyPt0Koah1uHoK0o4+/RRE05" crossorigin="anonymous"></script>

    <script>
      window.addEventListener("exdoc:loaded", () => {
        renderMathInElement(document.body, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
          ]
        });
      });
    </script>

    <script src="https://cdn.jsdelivr.net/npm/vega@5.20.2"></script>
    <script src="https://cdn.jsdelivr.net/npm/vega-lite@5.1.1"></script>
    <script src="https://cdn.jsdelivr.net/npm/vega-embed@6.18.2"></script>
    <script>
      document.addEventListener("DOMContentLoaded", function () {
        for (const codeEl of document.querySelectorAll("pre code.vega-lite")) {
          try {
            const preEl = codeEl.parentElement;
            const spec = JSON.parse(codeEl.textContent);
            const plotEl = document.createElement("div");
            preEl.insertAdjacentElement("afterend", plotEl);
            vegaEmbed(plotEl, spec);
            preEl.remove();
          } catch (error) {
            console.log("Failed to render Vega-Lite plot: " + error)
          }
        }
      });
    </script>
    """
  end

  defp before_closing_body_tag(_), do: ""
end
