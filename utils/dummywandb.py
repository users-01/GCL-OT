class DummyWandb:
    def init(self, *args, **kwargs): return self
    def log(self, *args, **kwargs): pass
    def finish(self): pass
    def watch(self, *args, **kwargs): pass
    def config(self):pass
    def __getattr__(self, name): return self  # 支持 wandb.run 等
