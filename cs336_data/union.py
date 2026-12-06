class UnionFind:

    def __init__(self, paths: list[str]):
        self.parent = {p: p for p in paths}
        self.rank = {p: 0 for p in paths}

    def find(self, path: str) -> str:
        parent = self.parent[path]
        while parent != self.parent[parent]:
            self.parent[parent] = self.parent[self.parent[parent]]
            parent = self.parent[parent]
        return parent

    def union(self, path1: str, path2: str) -> bool:
        p1, p2 = self.find(path1), self.find(path2)
        if p1 == p2:
            return False
        else:
            if self.rank[p1] > self.rank[p2]:
                self.parent[p2] = p1
            elif self.rank[p1] < self.rank[p2]:
                self.parent[p1] = p2
            else:
                self.parent[p2] = p1
                self.rank[p1] += 1
            return True
