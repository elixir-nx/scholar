defmodule Scholar.CheatsheetTest do
  use ExUnit.Case, async: true

  doctest_file("guides/cheatsheets/scholar.cheatmd")
  doctest_file("guides/cheatsheets/scikit_learn_scholar.cheatmd")
end
