# AlphaZero

An implementation of the AlphaZero algorithm for connect4.

## Problems

There is a problem when using a libtorch version for CUDA 12.8 downloaded from the [official website](https://pytorch.org/get-started/locally/) with python3.12. The problem is described [here](https://github.com/pytorch/pytorch/issues/159224).

## Git hooks

To run formatting and lint checks before each push, enable the repository hook:

```sh
git config core.hooksPath .githooks
```

The hook requires the project Python environment and a configured CMake build, as the C++ lint task uses both.
