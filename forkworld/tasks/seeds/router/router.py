from pattern import match
from query import split_url


class Router:
    def __init__(self):
        self.routes = []

    def add(self, method, pattern, handler):
        self.routes.append((method.upper(), pattern, handler))

    def dispatch(self, method, url):
        path, query = split_url(url)
        allowed = False
        for wanted, pattern, handler in self.routes:
            params = match(pattern, path)
            if params is None:
                continue
            if wanted != method.upper():
                allowed = True
                continue
            return 200, handler(params, query)
        if allowed:
            return 405, None
        return 404, None
