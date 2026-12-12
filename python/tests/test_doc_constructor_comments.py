"""_parse_constructor reads a signature that carries // comments."""
import importlib

doc = importlib.import_module("AI4BayesCode.doc")


def test_parse_constructor_ignores_comments_in_the_signature():
    src = ("class Foo {\npublic:\n"
           "Foo(const arma::mat& data,   // n x p data matrix\n"
           "    int K = 3,               // number of components, n >= K\n"
           "    double a = 1.0)\n"
           "{}\n};\n")
    out = doc._parse_constructor(src, "Foo")
    assert [(a["name"], a.get("default")) for a in out] == [
        ("data", None), ("K", "3"), ("a", "1.0")]
