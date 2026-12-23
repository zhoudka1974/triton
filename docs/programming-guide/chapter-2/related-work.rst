============
Related Work
============

At first sight, Triton may seem like just yet another DSL for DNNs. The purpose of this section is to contextualize Triton and highlight its differences with the two leading approaches in this domain: polyhedral compilation and scheduling languages.
乍一看，Triton 似乎不过是另一种针对深度神经网络（DNNs）的领域特定语言（DSL）。本节的目的是为 Triton 提供背景定位，并突出其与该领域两种主流方法的差异：多面体编译和调度语言。

----------------------
Polyhedral Compilation
----------------------

Traditional compilers typically rely on intermediate representations, such as LLVM-IR [LATTNER2004]_, that encode control flow information using (un)conditional branches. This relatively low-level format makes it difficult to statically analyze the runtime behavior (e.g., cache misses) of input programs, and to  automatically optimize loops accordingly through the use of tiling [WOLFE1989]_, fusion [DARTE1999]_ and interchange [ALLEN1984]_. To solve this issue, polyhedral compilers [ANCOURT1991]_ rely on program representations that have statically predictable control flow, thereby enabling aggressive compile-time program transformations for data locality and parallelism. Though this strategy has been adopted by many languages and compilers for DNNs such as Tiramisu [BAGHDADI2021]_, Tensor Comprehensions [VASILACHE2018]_, Diesel [ELANGO2018]_ and the Affine dialect in MLIR [LATTNER2019]_, it also comes with a number of limitations that will be described later in this section.
传统编译器通常依赖于中间表示（如 LLVM-IR [LATTNER2004]），这种表示使用条件/无条件分支来编码控制流信息。这种相对低级的格式使得静态分析输入程序的运行时行为（例如缓存未命中）变得困难，也难以通过分块 [WOLFE1989]、融合 [DARTE1999]_ 和交换 [ALLEN1984]_ 等技术自动优化循环。为解决这一问题，多面体编译器 [ANCOURT1991]_ 依赖具有静态可预测控制流的程序表示，从而能够在编译时对程序进行针对数据局部性和并行性的激进变换。尽管这一策略已被许多 DNN 领域的语言和编译器采用（如 Tiramisu [BAGHDADI2021]、Tensor Comprehensions [VASILACHE2018]、Diesel [ELANGO2018]_ 以及 MLIR 中的仿射方言 [LATTNER2019]_），但它也存在一些局限性，将在本节后面描述。
++++++++++++++++++++++
Program Representation
++++++++++++++++++++++

Polyhedral compilation is a vast area of research. In this section we only outline the most basic aspects of this topic, but readers interested in the solid mathematical foundations underneath may refer to the ample literature on linear and integer programming.

多面体编译是一个广阔的研究领域。在本节中，我们仅概述该主题的最基本方面，但对其底层坚实数学基础感兴趣的读者可以参考关于线性规划和整数规划的丰富文献。
￼
术语解析：
英文术语                   中文翻译      说明
Polyhedral compilation    多面体编译    基于多面体模型的编译优化技术
solid mathematical foundations坚实的数学基础  指多面体理论、线性代数等数学支撑
ample literature 丰富的文献 大量相关研究论文和著作
linear programming 线性规划 优化问题的数学方法
integer programming 整数规划 变量取整数值的线性规划

.. table::
    :widths: 50 50

    +-----------------------------------------------------+-----------------------------------------------------+
    |                                                     |                                                     |
    |.. code-block:: C                                    | |pic1|                                              |
    |                                                     |                                                     |
    |   for(int i = 0; i < 3; i++)                        |                                                     |
    |   for(int j = i; j < 5; j++)                        |                                                     |
    |     A[i][j] = 0;                                    |                                                     |
    +-----------------------------------------------------+-----------------------------------------------------+

.. |pic1| image:: polyhedral-iteration.png
    :width: 300

Polyhedral compilers focus on a class of programs commonly known as **Static Control Parts** (SCoP), *i.e.*, maximal sets of consecutive statements in which conditionals and loop bounds are affine functions of surrounding loop indices and global invariant parameters. As shown above, programs in this format always lead to iteration domains that are bounded by affine inequalities, i.e., polyhedral. These polyhedra can also be defined algebraically; for the above example:
多面体编译器专注于一类通常被称为静态控制部分（SCoP）的程序，即最大连续语句集，其中条件语句和循环边界是周围循环索引和全局不变参数的仿射函数。如上所示，这种格式的程序总是产生由仿射不等式界定的迭代域，即多面体形。这些多面体也可以代数地定义；对于上述示例：

术语解析：
英文术语	中文翻译	说明
Static Control Parts (SCoP)	静态控制部分	程序中控制流可静态分析的最大区域
affine functions	仿射函数	形如 a*x + b 的线性函数
loop indices	循环索引	循环变量（如 i, j, k）
global invariant parameters	全局不变参数	在循环执行过程中保持不变的参数
iteration domains	迭代域	循环变量的取值范围
affine inequalities	仿射不等式	用仿射函数表示的约束条件
polyhedral	多面体形	由多个平面围成的几何形状
algebraically	代数地	用数学方程和不等式描述
.. math::

  \mathcal{P} = \{ i, j \in \mathbb{Z}^2
  ~|~
  \begin{pmatrix}
  1 & 0 \\
  -1 & 0 \\
  -1 & 1 \\
  0 & -1 \\
  \end{pmatrix}
  \begin{pmatrix}
  i \\
  j
  \end{pmatrix}
  +
  \begin{pmatrix}
  0 \\
  2 \\
  0 \\
  4
  \end{pmatrix}
  \geq
  0
  \}


Each point :math:`(i, j)` in :math:`\mathcal{P}` represents a *polyhedral statement*, that is a program statement which (1) does not induce control-flow side effects (e.g., :code:`for`, :code:`if`, :code:`break`) and (2) contains only affine functions of loop indices and global parameters in array accesses. To facilitate alias analysis, array accesses are also mathematically abstracted, using so-called *access function*. In other words, :code:`A[i][j]` is simply :code:`A[f(i,j)]` where the access function :math:`f` is defined by:

.. math::

  f(i, j) = \begin{pmatrix}
  1 & 0\\
  0 & 1\\
  \end{pmatrix}
  \begin{pmatrix}
  i\\
  j
  \end{pmatrix}
  =
  (i, j)


Note that the iteration domains of an SCoP does not specify the order in which its statements shall execute. In fact, this iteration domain may be traversed in many different possible legal orders, i.e. *schedules*. Formally, a schedule is defined as a p-dimensional affine transformation :math:`\Theta` of loop indices :math:`\mathbf{x}` and global invariant parameters :math:`\mathbf{g}`:

.. math::
  \Theta_S(\mathbf{x}) = T_S \begin{pmatrix}
  \vec{x}\\
  \vec{g}\\
  1
  \end{pmatrix}
  \qquad
  T_S \in \mathbb{Z} ^{p \times (\text{dim}(\mathbf{x}) + \text{dim}(\mathbf{g}) + 1)}


Where :math:`\Theta_S(\mathbf{x})` is a p-dimensional vector representing the slowest to fastest growing indices (from left to right) when traversing the loop nest surrounding :math:`S`. For the code shown above, the original schedule defined by the loop nest in C can be retrieved by using:

.. math::
  \Theta_S(\mathbf{x}) = \begin{pmatrix}
  1 & 0 \\
  0 & 1 \\
  \end{pmatrix}
  \begin{pmatrix}
  i & j
  \end{pmatrix}^T
  =
  \begin{pmatrix}
  i & j
  \end{pmatrix}^T


where :math:`i` and :math:`j` are respectively the slowest and fastest growing loop indices in the nest. If :math:`T_S` is a vector (resp. tensor), then :math:`\Theta_S` is a said to be one-dimensional (resp. multi-dimensional).

++++++++++
Advantages
++++++++++

Programs amenable to polyhedral compilation can be aggressively transformed and optimized. Most of these transformations actually boil down to the production of  schedules and iteration domains that enable loop transformations promoting parallelism and spatial/temporal data locality (e.g., fusion, interchange, tiling, parallelization).

Polyhedral compilers can also automatically go through complex verification processes to ensure that the semantics of their input program is preserved throughout this optimization phase. Note that polyhedral optimizers are not incompatible with more standard optimization techniques. In fact, it is not uncommon for these systems to be implemented as a set of LLVM passes that can be run ahead of more traditional compilation techniques [GROSSER2012]_.

All in all, polyhedral machinery is extremely powerful, when applicable. It has been shown to support most common loop transformations, and has indeed achieved performance comparable to state-of-the-art GPU libraries for dense matrix multiplication [ELANGO2018]_. Additionally, it is also fully automatic and doesn't require any hint from programmers apart from source-code in a C-like format.

+++++++++++
Limitations
+++++++++++

Unfortunately, polyhedral compilers suffer from two major limitations that have prevented its adoption as a universal method for code generation in neural networks.

First, the set of possible program transformations :math:`\Omega = \{ \Theta_S ~|~ S \in \text{program} \}` is large, and grows with the number of statements in the program as well as with the size of their iteration domain. Verifying the legality of each transformation can also require the resolution of complex integer linear programs, making polyhedral compilation very computationally expensive. To make matters worse, hardware properties (e.g., cache size, number of SMs) and contextual characteristics (e.g., input tensor shapes) also have to be taken into account by this framework, leading to expensive auto-tuning procedures [SATO2019]_.

Second, the polyhedral framework is not very generally applicable; SCoPs are relatively common [GIRBAL2006]_ but require loop bounds and array subscripts to be affine functions of loop indices, which typically only occurs in regular, dense computations. For this reason, this framework still has to be successfully applied to sparse -- or even structured-sparse -- neural networks, whose importance has been rapidly rising over the past few years.

On the other hand, blocked program representations advocated by this dissertation are less restricted in scope and can achieve close to peak performance using standard dataflow analysis.


--------------------
Scheduling Languages
--------------------

Separation of concerns [DIJKSTRA82]_ is a well-known design principle in computer science: programs should be decomposed into modular layers of abstraction that separate the semantics of their algorithms from the details of their implementation. Systems like Halide and TVM push this philosophy one step further, and enforce this separation at the grammatical level through the use of a  **scheduling language**. The benefits of this methodology are particularly visible in the case of matrix multiplication, where, as one can see below, the definition of the algorithm (Line 1-7) is completely disjoint from its implementation (Line 8-16), meaning that both can be maintained, optimized and distributed independently.

.. code-block:: python
  :linenos:

  // algorithm
  Var x("x"), y("y");
  Func matmul("matmul");
  RDom k(0, matrix_size);
  RVar ki;
  matmul(x, y) = 0.0f;
  matmul(x, y) += A(k, y) * B(x, k);
  // schedule
  Var xi("xi"), xo("xo"), yo("yo"), yi("yo"), yii("yii"), xii("xii");
  matmul.vectorize(x, 8);
  matmul.update(0)
      .split(x, x, xi, block_size).split(xi, xi, xii, 8)
      .split(y, y, yi, block_size).split(yi, yi, yii, 4)
      .split(k, k, ki, block_size)
      .reorder(xii, yii, xi, ki, yi, k, x, y)
      .parallel(y).vectorize(xii).unroll(xi).unroll(yii);


The resulting code may however not be completely portable, as schedules can sometimes rely on execution models (e.g., SPMD) or hardware intrinsics (e.g., matrix-multiply-accumulate) that are not widely available. This issue can be mitigated by auto-scheduling mechanisms [MULLAPUDI2016]_.

++++++++++
Advantages
++++++++++

The main advantage of this approach is that it allows programmers to write an algorithm *only once*, and focus on performance optimization separately. It makes it possible to manually specify optimizations that a polyhedral compiler wouldn't be able to figure out automatically using static data-flow analysis.

Scheduling languages are, without a doubt, one of the most popular approaches for neural network code generation. The most popular system for this purpose is probably TVM, which provides good performance across a wide range of platforms as well as built-in automatic scheduling mechanisms.

+++++++++++
Limitations
+++++++++++

This ease-of-development comes at a cost. First of all, existing systems that follow this paradigm tend to be noticeably slower than Triton on modern hardware when applicable (e.g., V100/A100 tensor cores w/ equal tile sizes). I do believe that this is not a fundamental issue of scheduling languages -- in the sense that it could probably be solved with more efforts -- but it could mean that these systems are harder to engineer. More importantly, existing scheduling languages generate loops whose bounds and increments cannot depend on surrounding loop indices without at least imposing severe constraints on possible schedules -- if not breaking the system entirely. This is problematic for sparse computations, whose iteration spaces may be irregular.

.. table::
    :widths: 50 50

    +-----------------------------------------------------+-----------------------------------------------------+
    |                                                     |                                                     |
    |.. code-block:: C                                    | |pic2|                                              |
    |                                                     |                                                     |
    |   for(int i = 0; i < 4; i++)                        |                                                     |
    |   for(int j = 0; j < 4; j++)                        |                                                     |
    |     float acc = 0;                                  |                                                     |
    |     for(int k = 0; k < K[i]; k++)                   |                                                     |
    |       acc += A[i][col[i, k]] * B[k][j]              |                                                     |
    |     C[i][j] = acc;                                  |                                                     |
    +-----------------------------------------------------+-----------------------------------------------------+

.. |pic2| image:: halide-iteration.png
    :width: 300

On the other hand, the block-based program representation that we advocate for through this work allows for block-structured iteration spaces and allows programmers to manually handle load-balancing as they wish.


----------
References
----------

.. [LATTNER2004] C. Lattner et al., "LLVM: a compilation framework for lifelong program analysis transformation", CGO 2004
.. [WOLFE1989] M. Wolfe, "More Iteration Space Tiling", SC 1989
.. [DARTE1999] A. Darte, "On the Complexity of Loop Fusion", PACT 1999
.. [ALLEN1984] J. Allen et al., "Automatic Loop Interchange", SIGPLAN Notices 1984
.. [ANCOURT1991] C. Ancourt et al., "Scanning Polyhedra with DO Loops", PPoPP 1991
.. [BAGHDADI2021] R. Baghdadi et al., "Tiramisu: A Polyhedral Compiler for Expressing Fast and Portable Code", CGO 2021
.. [VASILACHE2018] N. Vasilache et al., "Tensor Comprehensions: Framework-Agnostic High-Performance Machine Learning Abstractions", ArXiV 2018
.. [ELANGO2018] V. Elango et al. "Diesel: DSL for Linear Algebra and Neural Net Computations on GPUs", MAPL 2018
.. [LATTNER2019] C. Lattner et al., "MLIR Primer: A Compiler Infrastructure for the End of Moore’s Law", Arxiv 2019
.. [GROSSER2012] T. Grosser et al., "Polly - Performing Polyhedral Optimizations on a Low-Level Intermediate Representation", Parallel Processing Letters 2012
.. [SATO2019] Y. Sato et al., "An Autotuning Framework for Scalable Execution of Tiled Code via Iterative Polyhedral Compilation", TACO 2019
.. [GIRBAL2006] S. Girbal et al., "Semi-Automatic Composition of Loop Transformations for Deep Parallelism and Memory Hierarchies", International Journal of Parallel Programming 2006
.. [DIJKSTRA82] E. W. Dijkstra et al., "On the role of scientific thought", Selected writings on computing: a personal perspective 1982
.. [MULLAPUDI2016] R. Mullapudi et al., "Automatically scheduling halide image processing pipelines", TOG 2016
