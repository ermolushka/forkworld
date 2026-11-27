from pattern import match, split_path
from query import parse_query, split_url
from router import Router


def test_split_path():
    assert split_path("/a//b/") == ["a", "b"]
    assert split_path("/") == []


def test_match():
    assert match("/users/:id/posts/:post", "/users/7/posts/9") == {"id": "7", "post": "9"}
    assert match("/users", "/users/") == {}
    assert match("/users/:id", "/users") is None
    assert match("/users/:id", "/teams/7") is None


def test_parse_query():
    assert parse_query("a=1&b=&&a=2&c") == {"a": ["1", "2"], "b": [""], "c": [""]}
    assert parse_query("x=a=b") == {"x": ["a=b"]}
    assert parse_query("") == {}


def test_split_url():
    assert split_url("/a?x=1") == ("/a", {"x": ["1"]})


def make():
    router = Router()
    router.add("get", "/users/:id", lambda params, query: ("show", params["id"], query))
    router.add("DELETE", "/users/:id", lambda params, query: "gone")
    router.add("GET", "/health", lambda params, query: "ok")
    return router


def test_dispatch():
    assert make().dispatch("GET", "/users/5?full=1") == (200, ("show", "5", {"full": ["1"]}))
    assert make().dispatch("delete", "/users/5") == (200, "gone")
    assert make().dispatch("GET", "/health") == (200, "ok")


def test_errors():
    assert make().dispatch("POST", "/users/5") == (405, None)
    assert make().dispatch("GET", "/nope") == (404, None)
