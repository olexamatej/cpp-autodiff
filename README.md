# C++ Autodiff

A C++17 learning project for scalar reverse-mode automatic differentiation.
`Value` records arithmetic and elementary functions in a computation graph,
then propagates gradients with `backward()`.

Build and run the example with GNU Make and g++:

```sh
make run
```

The demo differentiates `(a + b) * a` at `a = 2` and `b = 3` and prints
gradients of 7 and 2. The current recursive implementation is intended for
small examples. Gradients can be incorrect when intermediate nodes are shared
between branches.
