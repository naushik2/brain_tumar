import numpy as np

class EarlyStopping:
    def __init__(self, patience=20, mode='max'):
        self.patience = patience
        self.mode = mode
        self.best = -np.inf if mode=='max' else np.inf
        self.count = 0
        self.should_stop = False

    def step(self, value):
        improved = (value > self.best) if self.mode=='max' else (value < self.best)
        if improved:
            self.best = value
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.should_stop = True
        return self.should_stop
